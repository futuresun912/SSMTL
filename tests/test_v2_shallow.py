import unittest
from pathlib import Path
import numpy as np

from ssmtl.deploy import CompactPredictor
from ssmtl.shallow import Model
from experiments.v2_shallow import design, parameters, project, restrict, row_path, select
from experiments.v2_voice import contrasts, voice
from experiments.v2_sampling import uniform_indices
from experiments.v2_summary import check, compare


class TestShallowExtensions(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(479)
        self.parts = [([self.rng.lognormal(size=(n+t, 16)) for t in range(3)],
                       [self.rng.normal(size=n+t) for t in range(3)]) for n in (24, 8, 9)]

    def test_acoustic_inductive_transform(self):
        before = voice(self.parts, 12)
        for x, y in zip(*self.parts[-1]):
            x[:] = .1
            y[:] = 300
        after = voice(self.parts, 12)
        for i in (0, 1):
            for a, b in zip(before[i][0], after[i][0]):
                np.testing.assert_allclose(a, b)
                self.assertEqual(a.shape[1], 12)
        with self.assertRaises(ValueError):
            contrasts(np.ones((2, 17)))

    def test_intercept_after_restriction(self):
        tr, va, _ = voice(self.parts, 12)
        _, (fit, mask, _, _, val) = select(tr, va, parameters("parkinsons", "full"), refit=False)
        pred = fit.predict(restrict(tr, mask)[0])
        for y, p in zip(tr[1], pred):
            self.assertAlmostEqual(y.mean(), p.mean())
        self.assertTrue(np.isfinite(val["nmse"]))

    def test_row_ties_and_constant_columns(self):
        model = Model(np.ones((1, 4, 2)), np.zeros(2), 0, 0., True)
        x = np.array([[1, 2, 1, 3], [2, 1, 2, 3]])
        out = list(row_path(model, [x, x], [.1, .5, .98]))
        self.assertEqual(len(out), 1)
        np.testing.assert_array_equal(out[0][1], [1, 1, 1, 0])
        self.assertEqual(list(row_path(model, [x*0, x*0])), [])

    def test_exact_prediction_snapshot(self):
        coef = self.rng.normal(size=(2, 6, 3))
        coef[:, 2] = 0
        model = Model(coef, self.rng.normal(size=3), 5, 0., True)
        x = self.rng.normal(size=(20, 6))
        mask = np.array([True, False, True, True, False, True])
        fit = project(model, ([x]*3, [self.rng.normal(size=20) for _ in range(3)]), mask)
        predictor = CompactPredictor.from_model(fit, mask)
        np.testing.assert_array_equal(predictor.columns, [0, 3, 5])
        expected = fit.predict([x[:, mask]]*3)
        np.testing.assert_allclose(predictor.shared(x), np.column_stack(expected))
        np.testing.assert_allclose(predictor.predict([x]*3), expected)
        np.testing.assert_allclose(predictor.predict([predictor.select(x)]*3, compact=True), expected)
        with self.assertRaises(ValueError):
            CompactPredictor.from_model(fit, np.ones(4))
        with self.assertRaises(ValueError):
            predictor.predict([x])

    def test_clipped_and_physical_maps(self):
        for name, width, nout, expected in [("rf1", 64, 8, 64), ("sarcos", 21, 7, 133)]:
            parts = [([self.rng.normal(size=(n, width))]*nout, [self.rng.normal(size=n)]*nout)
                     for n in (12, 4, 4)]
            tr, va, te = design(name, parts)
            self.assertEqual(tr[0][0].shape, (12, expected))
            self.assertEqual(len(te[1]), nout)
            np.testing.assert_allclose(tr[0][0].mean(0), 0., atol=1.e-12)
            self.assertTrue(np.isfinite(va[0]).all())

    def test_uniform_draw_protocol(self):
        y = np.repeat(np.arange(7), np.arange(310, 380, 10))
        ids = uniform_indices(y, 2023)
        self.assertEqual(list(map(len, ids)), [1200, 400, 400])
        self.assertEqual(len(np.unique(np.concatenate(ids))), 2000)
        counts = np.bincount(y[np.concatenate(ids)])
        self.assertEqual(counts.max()-counts.min(), 1)

    def test_audit_rejects_repeated_seed(self):
        with self.assertRaises(ValueError):
            check([dict(seed=1), dict(seed=1)], [1, 2])

    def test_recalculate_archived_scores(self):
        rows = compare(Path(__file__).resolve().parents[1] / "results")
        self.assertEqual(len(rows), 18)
        for row in rows:
            for block in ("paired", "fresh"):
                sign = 1 if row["direction"] == "max" else -1
                margin = sign * (row[block] - float(row["paper"]))
                self.assertAlmostEqual(margin, row[block+"_margin"])
                self.assertEqual(int(margin >= 0), row[block+"_pass"])


if __name__ == "__main__":
    unittest.main()
