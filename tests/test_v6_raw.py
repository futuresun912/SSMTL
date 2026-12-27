"""Check initialization, four-term controls and the paired raw-input archive."""
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from experiments import v6_raw as raw

RESULTS = Path(__file__).resolve().parents[1]/'results'


class RawDepth(unittest.TestCase):
    def test_direction_is_only_ablation_difference(self):
        for p, q in zip(raw.ARMS['full'],raw.ARMS['four']):
            self.assertEqual(raw.replace(p, direction=0.), q)
        self.assertEqual(raw.ARMS['v5'],tuple(raw.base.ARMS['full']))
        self.assertEqual(raw.ARMS['full'],raw.ARMS['varied'])
        self.assertTrue(any(p.direction > 0. for p in raw.ARMS['full']))

    def test_common_start_and_separate_shuffle(self):
        x = np.random.default_rng(91).normal(size=(511,54)).astype('float32')
        y = np.arange(len(x))%7
        before = torch.get_rng_state()
        with patch.object(raw,'EPOCHS',1):
            a,x0 = raw.fit(x,y,101,'full')
            b,x1 = raw.fit(x,y,102,'full')
            c,x2 = raw.fit(x,y,101,'four')
            d,_ = raw.fit(x,y,101,'full')
        self.assertEqual(x0,x1)
        self.assertEqual(x0,x2)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertFalse(torch.equal(a.weights[0],b.weights[0]))
        self.assertFalse(torch.equal(a.weights[0],c.weights[0]))
        self.assertTrue(torch.equal(a.weights[0],d.weights[0]))
        self.assertTrue(all(l['neuron_zero']==l['weight_zero']==0 for l in x0))

    def test_summary_and_count(self):
        for file,dev in [('v6_raw_dev',True),('v6_raw',False)]:
            rows = raw.read(RESULTS/(file+'.jsonl'))
            ref = raw.read(RESULTS/(file+'_summary.csv'))
            args = raw.cases(dev)
            stats = raw.summarize(rows,*args,dev)
            self.assertEqual(len(stats),len(ref))
            for a,b in zip(stats,ref):
                self.assertEqual(a.keys(),b.keys())
                for k,v in a.items():
                    if isinstance(v,str):
                        self.assertEqual(v,b[k])
                    else:
                        self.assertAlmostEqual(v,float(b[k]),places=10)
                def all_strict(r):
                    for key,sign in raw.DIRECTIONS.items():
                        x,y,z = [l[key]*sign for l in r['layers']]
                        if not x < y < z:
                            return False
                    return True
                self.assertEqual(a['all_strict'],sum(all_strict(r) for r in rows
                                                     if r['variant']==a['variant']))
            if dev:
                with self.assertRaises(ValueError):
                    raw.summarize([dict(rows[0], top1=.9), *rows[1:]], *args, dev)
            with self.assertRaises(ValueError):
                raw.summarize(rows[:-1], *args, dev)
            with self.assertRaises(ValueError):
                raw.summarize([rows[1],*rows[1:]],*args,dev)
