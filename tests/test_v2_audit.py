import unittest
from pathlib import Path
import numpy as np

from experiments.v2_audit import audit
from experiments.v2_summary import read


class TestResults(unittest.TestCase):
    def test_ordered_score_archive(self):
        folder = Path(__file__).resolve().parents[1] / "results"
        table = audit(folder)
        self.assertEqual(len(table), 108)
        saved = read(folder / "v2_ordered_comparison.csv")
        self.assertEqual(len(saved), len(table))
        for expected, actual in zip(table, saved):
            for k in ("mean", "sd", "margin", "meets"):
                self.assertAlmostEqual(expected[k], float(actual[k]))
            for k in ("block", "cover_sampling", "dataset", "metric"):
                self.assertEqual(expected[k], actual[k])

    def test_synthetic_support(self):
        rows = read(Path(__file__).resolve().parents[1] / "results/v2_synthetic.csv")
        kept = [r for r in rows if r["method"] == "SSMTLm+refit"]
        self.assertEqual(len(kept), 60)
        self.assertEqual(len(set((r["scenario"], r["seed"]) for r in kept)), 60)
        for key in ("exact_rows", "exact_entries"):
            self.assertTrue(np.all([float(r[key]) == 1 for r in kept]))
