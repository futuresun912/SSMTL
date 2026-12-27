"""Checks on imposed depth ordering, reconstruction and validation safety."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ssmtl.deep import SoftSharingMLP, scores
from experiments.v2_cover import calibrate, layer_stats
from experiments.v2_deep_compact import compact_info
from experiments.v2_ordered import masks, ordered, reconstruct, select, targets, TOLERANCE


class OrderedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = SoftSharingMLP(54, 7)
        self.train = torch.randn(128, 54)

    @torch.no_grad()
    def test_order_and_physical_removal(self):
        model = self.model
        model.weights[1][:, :10].zero_()
        before = [w.clone() for w in model.weights]
        data = targets(model, self.train)
        for strength in (0., 1., 1.5):
            support = masks(model, data, strength)
            sparse = reconstruct(model, data, support)
            self.assertTrue(ordered(layer_stats(sparse)))
            for i, active in enumerate(support):
                self.assertFalse((active & (model.weights[i] == 0)).any())
                self.assertTrue((sparse.weights[i][~active] == 0).all())
                rows = active.any(2)
                self.assertTrue((sparse.biases[i].squeeze(1)[~rows] == 0).all())
                self.assertTrue((sparse.weights[i+1].transpose(1, 2)[~rows] == 0).all())
            self.assertGreater(compact_info(sparse, self.train)['parameter_reduction'], 0)
        for w, old in zip(model.weights, before):
            torch.testing.assert_close(w, old)

    @torch.no_grad()
    def test_full_support_matches_original(self):
        data = targets(self.model, self.train)
        full = [torch.ones_like(w, dtype=torch.bool) for w in list(self.model.weights)[:-1]]
        result = reconstruct(self.model, data, full)
        torch.testing.assert_close(result(self.train), self.model(self.train),
                                   atol=1.e-5, rtol=1.e-4)

    @torch.no_grad()
    def test_validation_and_fallback(self):
        w, p = torch.ones(7), torch.zeros(7)
        v, y = torch.randn(70, 54), np.arange(70) % 7
        base = scores(y, calibrate(self.model(v), w, p).numpy())
        with patch('experiments.v2_ordered.STRENGTHS', (.5,)):
            chosen, strength, _, val = select(self.model, w, p, self.train, v, y)
            for k in ('acc', 'auc'):
                self.assertGreaterEqual(val[k], base[k] - TOLERANCE)
            self.assertTrue(ordered(layer_stats(chosen)) or strength is None)
        with patch('experiments.v2_ordered.STRENGTHS', ()):
            fallback, strength, _, val = select(self.model, w, p, self.train, v, y)
            self.assertIsNone(strength)
            self.assertIs(fallback, self.model)
            self.assertEqual(val, base)


if __name__ == '__main__':
    unittest.main()
