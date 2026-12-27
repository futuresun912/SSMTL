import unittest
import numpy as np
import torch
from torch.nn import functional as F

from experiments.deep import split_indices, preprocess
from experiments.deep_benchmark import loop_penalty
from experiments.deep_structure import diagnostics
from experiments.deep_summary import selected_rows
from experiments.deep_extended import sensor_transform, forest_transform
from ssmtl.deep import GroupAdam, Penalty, SoftSharingMLP, scores, sparse_group_prox_


class TestDeep(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)

    def test_values_and_gradients(self):
        model = SoftSharingMLP(4, 3, (5, 2)).double()
        for reg in (Penalty(.12, .03, 2), Penalty(.1, 0, 5), Penalty(0, .1, 2)):
            a, b = model.penalty(reg), loop_penalty(model, reg)
            torch.testing.assert_close(a, b)
            g = torch.autograd.grad(a, list(model.weights))
            h = torch.autograd.grad(b, list(model.weights))
            for gi, hi in zip(g, h):
                torch.testing.assert_close(gi, hi)

    def test_batched_forward(self):
        model = SoftSharingMLP(4, 3, (2, 5))
        x = torch.randn(3, 8, 4)
        expected = []
        for i in range(3):
            z = x[i]
            for k, (w, b) in enumerate(zip(model.weights, model.biases)):
                z = F.linear(F.leaky_relu(z) if k else z, w[i], b[i, 0])
            expected.append(z)
        torch.testing.assert_close(model(x), torch.cat(expected, 1))
        torch.testing.assert_close(model(x[0]), model(x[0].expand(3, -1, -1)))

    def test_group_shrinkage(self):
        w = torch.tensor([[4., -5.], [1., 1.], [2., 1.]])
        sparse_group_prox_(w, 1., 1., 2.)
        torch.testing.assert_close(w, torch.tensor([[1.8, -2.4], [0., 0.], [0., 0.]]))
        model = SoftSharingMLP(4, 3, (5, 2))
        opt = GroupAdam(model, Penalty())
        for w in model.weights:
            with torch.no_grad():
                w.zero_()
        model.penalty(Penalty()).backward()
        opt.step()
        for w in model.weights:
            self.assertTrue(torch.isfinite(w).all())
            self.assertEqual(0, w.count_nonzero().item())

    def test_auc_is_per_task(self):
        # Perfect within-task rankings with offsets give poor pooled ranking.
        y = np.array([0, 1, 2, 0, 1, 2])
        z = np.eye(3)[y] + np.array([50, -10, -30])
        s = scores(y, z)
        self.assertEqual(s["auc"], 1.)
        self.assertAlmostEqual(s["acc"], 5/9)
        self.assertAlmostEqual(s["top1"], 1/3)
        with self.assertRaises(ValueError):
            scores(y[:2], z[:2])

    def test_splits_and_scaling(self):
        y = np.arange(1000) % 4
        x = np.random.default_rng(0).normal(size=(len(y), 5))
        ids = split_indices(y, 200, 8)
        self.assertEqual([len(j) for j in ids], [120, 40, 40])
        self.assertEqual(len(np.unique(np.concatenate(ids))), 200)
        a = preprocess("ssd", x, ids)
        x[ids[2]] += 300
        b = preprocess("ssd", x, ids)
        for k in (0, 1):
            np.testing.assert_array_equal(a[k], b[k])

    def test_candidate_selection_ignores_test(self):
        standard = dict(seed=5, dataset="ssd", seconds=10, val_acc=.9, val_auc=.8, auc=1.)
        extended = dict(standard, seconds=20, val_auc=.9, auc=.4)
        row, = selected_rows([standard], [extended])
        self.assertEqual(row["selected"], "extended")
        self.assertEqual(row["auc"], .4)
        self.assertEqual(row["train_seconds_both"], 30)
        extended["val_auc"] = .8
        self.assertEqual(next(selected_rows([standard], [extended]))["selected"], "standard")
        with self.assertRaises(ValueError):
            list(selected_rows([standard], [dict(extended, seed=6)]))

    def test_extension_preprocessing_fit_only_on_train(self):
        for transform, d in ((sensor_transform, 48), (forest_transform, 54)):
            rng = np.random.default_rng(123)
            parts = [rng.normal(size=(n, d)) for n in (120, 40, 40)]
            for part in parts:
                part[:, :3] = part[:, :1]
            before = transform(parts)
            parts[-1][:] += 999
            after = transform(parts)
            for i in (0, 1):
                np.testing.assert_array_equal(before[i], after[i])
                self.assertTrue(np.isfinite(after[i]).all())

    def test_correlation_excludes_undefined(self):
        w = np.array([[[1., 2.], [0., 0.]], [[3., 4.], [0., 0.]]])
        stat = diagnostics(w)
        self.assertEqual(stat["unit_count"], 1)
        self.assertAlmostEqual(stat["unit_r"], 1.)
        self.assertEqual(stat["neuron_zero"], .5)


if __name__ == "__main__":
    unittest.main()
