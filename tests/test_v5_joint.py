"""Check matched joint fits and strict, same-checkpoint counts."""
import copy
import unittest
from pathlib import Path
import numpy as np
import torch

from experiments.v5_joint import ARMS, fit, measure, read, prepare, DIRECTIONS
from experiments.v5_cover import draw

ROOT = Path(__file__).resolve().parents[1]


class JointStudy(unittest.TestCase):
    def test_matched_initialization_and_reproducibility(self):
        x = np.random.default_rng(23).normal(size=(7,42,54)).astype(np.float32)
        y = np.tile(np.arange(7), 6)
        before = torch.get_rng_state()
        a, w, initial = fit(x,y,11,ARMS['joint'],epochs=1)
        b, _, other = fit(x,y,11,ARMS['four'],epochs=1)
        c, _, _ = fit(x,y,11,ARMS['joint'],epochs=1)
        self.assertEqual(initial, other)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertTrue(torch.equal(a.weights[0],c.weights[0]))
        self.assertFalse(torch.equal(a.weights[0],b.weights[0]))
        torch.testing.assert_close(w,torch.full_like(w,6.**.5))
        with self.assertRaises(ValueError):
            fit(x,y*0,11,ARMS['joint'],epochs=1)

    def test_holdout_isolation(self):
        from unittest.mock import patch
        y = np.repeat(np.arange(7),600)
        x = np.arange(len(y))
        tr, va, te = draw(y, 8701, 'sqrt')
        for dev, ix, holdout in [(True,tr,va),(False,np.r_[tr,va],te)]:
            with patch('experiments.v5_joint.transform',return_value=((1,2),None)) as transform:
                a,b,train,test,counts = prepare(x,y,8701,dev)
                parts,labels,seed = transform.call_args.args
                self.assertFalse(np.intersect1d(parts[0],te).size)
                self.assertFalse(np.intersect1d(parts[0],parts[1]).size)
                np.testing.assert_array_equal(parts[0], ix)
                np.testing.assert_array_equal(parts[1], holdout)
                np.testing.assert_array_equal(labels,y[ix])
                np.testing.assert_array_equal(counts,np.bincount(y[va]))

    def test_archive_and_joint_hits(self):
        rows = read(ROOT/'results/v5_joint.jsonl')
        expected = read(ROOT/'results/v5_joint_summary.csv')
        summary = measure(rows)
        self.assertEqual(len(summary),len(expected))
        for row,ref in zip(summary,expected):
            self.assertEqual(row.keys(),ref.keys())
            for k,v in row.items():
                if isinstance(v,str):
                    self.assertEqual(v,ref[k])
                else:
                    self.assertAlmostEqual(float(ref[k]),v,places=11)
            fits = [x for x in rows if (x['split'],x['variant'])==(row['split'],row['variant'])]
            def passes(x):
                for key,sign in DIRECTIONS.items():
                    a,b,c = (l[key]*sign for l in x['layers'])
                    if not a < b < c:
                        return False
                return x['auc']>=.9566 and x['acc']>=.8904
            self.assertEqual(row['simultaneous'],sum(map(passes,fits)))
        with self.assertRaises(ValueError):
            measure(rows[:-1])
        wrong = copy.deepcopy(rows)
        wrong[1]['initial'][0]['weight_zero'] = 1.
        with self.assertRaises(ValueError):
            measure(wrong)

    def test_paired_cohort(self):
        rows = read(ROOT/'results/v5_joint_paired.jsonl')
        result = measure(rows, paired=True)
        self.assertEqual(len(result), 2)
        for r, ref in zip(result, read(ROOT/'results/v5_joint_paired_summary.csv')):
            self.assertEqual(r.keys(), ref.keys())
            for k, v in r.items():
                if isinstance(v,str):
                    self.assertEqual(v,ref[k])
                else:
                    self.assertAlmostEqual(float(ref[k]),v,places=11)
        base = [x for tag in ('sqrt','sqrt_extra')
                for x in read(ROOT/f'results/v5_cover_{tag}.jsonl') if x['method']=='refit']
        for row, orig in zip([r for r in rows if r['variant']=='joint'],base):
            for k in ('seed','counts','validation_counts'):
                self.assertEqual(row[k],orig[k])

    def test_validation_calibration(self):
        from experiments.v5_calibration import SEEDS
        rows = read(ROOT/'results/v5_calibration.csv')
        self.assertEqual(len(rows), 17*len(SEEDS))
        for seed in SEEDS:
            configs = {(x['link'],float(x['temperature'])) for x in rows if int(x['seed'])==seed}
            self.assertEqual(len(configs),17)
            self.assertIn(('sigmoid',1.),configs)
        self.assertFalse(any('test' in k for k in rows[0]))
