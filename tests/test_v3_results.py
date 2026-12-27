from pathlib import Path
import unittest
import numpy as np
from experiments.v2_summary import check, read
from experiments.v3_audit import summarize
from experiments.v3_shallow import SEEDS


class TestMethodResults(unittest.TestCase):
    folder = Path(__file__).resolve().parents[1] / "results"

    def test_archived_comparisons(self):
        tables = summarize(self.folder)
        for rows, name in zip(tables, ("comparison", "ablation_summary", "shallow_summary")):
            saved = read(self.folder / f"v3_{name}.csv")
            self.assertEqual(len(saved), len(rows))
            for expected, actual in zip(rows, saved):
                self.assertEqual(set(actual), set(expected))
                for key, value in expected.items():
                    if isinstance(value, str):
                        self.assertEqual(value, actual[key])
                    else:
                        self.assertAlmostEqual(value, float(actual[key]))

    def test_capped_controls_follow_identical_trajectory(self):
        original = read(self.folder / "v3_ablation_isolet.csv")
        for variant in ("element", "task"):
            runs = check(read(self.folder / f"v3_convergence_{variant}.csv"), SEEDS)
            source = check([r for r in original if r["variant"] == variant], SEEDS)
            for a, b in zip(source, runs):
                self.assertEqual(a["nmse"], b["capped_nmse"])
                self.assertGreaterEqual(int(b["updates"]), int(a["updates"]))
                self.assertLessEqual(float(b["relative_change"]), 1.e-4)

    def test_multilinear_coverage(self):
        rows = read(self.folder / "v3_multilinear.csv")
        for model in ("lasso", "column", "tensor"):
            group = check([r for r in rows if r["model"] == model], SEEDS)
            self.assertTrue(np.isfinite([float(r["nmse"]) for r in group]).all())

    def test_matched_term_omissions(self):
        from experiments.v3_single import TARGETS, SEEDS
        data = read(self.folder / 'v3_single.csv')
        expected = {(seed, k, layer) for seed in SEEDS for k in TARGETS for layer in (1, 2, 3)}
        self.assertEqual(len(data), len(expected))
        full = {r['seed']: r for r in read(self.folder / 'v3_structure.jsonl')
                if r['variant'] == 'full' and r['origin'] == 1 and not r['shared']}
        for row in data:
            seed, key, layer = int(row['seed']), row['drop'], int(row['layer'])
            expected.remove((seed, key, layer))
            target = full[seed]['layers'][layer-1][TARGETS[key]]
            self.assertAlmostEqual(float(row['full_sum']), target)
            self.assertAlmostEqual(float(row['ratio']), target/float(row['omitted_sum']))
            self.assertEqual(int(row['full_lower']), int(target < float(row['omitted_sum'])))
            for name in ('acc', 'auc', 'top1'):
                self.assertAlmostEqual(float(row['full_'+name]), full[seed][name])

    def test_validation_only_sections(self):
        from experiments.v3_sensitivity import grid, SEEDS, CENTERS
        for name, count in [('cover', 27), ('rf1', 18)]:
            points = list(grid(name))
            self.assertEqual(len(set(points)), count)
            expected = {(seed, p) for seed in SEEDS for p in points}
            rows = read(self.folder / f'v3_sensitivity_{name}.csv')
            self.assertEqual(len(rows), len(expected))
            for row in rows:
                point = tuple(float(row[k]) for k in ('gamma1', 'gamma2', 'phi'))
                self.assertLessEqual(sum(a != b for a, b in zip(point, CENTERS[name])), 1)
                expected.remove((int(row['seed']), point))
                self.assertNotIn('test_nmse', row)
                self.assertTrue(np.isfinite(float(row['val_nmse'])))
