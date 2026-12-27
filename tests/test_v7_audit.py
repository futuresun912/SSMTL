"""Check archived estimates, budgets and fixed configurations without downloading data."""
from copy import deepcopy
from pathlib import Path
import unittest

from experiments.v2_summary import ROOT,read
from experiments.v7_audit import build,validate,groups,paired
from experiments.v7_cover import SEEDS
from experiments.v7_reproduce import commands


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = ROOT/'results'
        cls.full = [r for r in read(cls.out/'v7_cover_natural.jsonl') if r['arm']=='full']

    def test_rebuild(self):
        tables = build(self.out)
        for name,rows in tables.items():
            archived = read(self.out/f'v7_{name}.csv')
            self.assertEqual(len(archived),len(rows))
            for new,old in zip(rows,archived):
                self.assertEqual(new.keys(),old.keys())
                for k,x in new.items():
                    if isinstance(x,str):
                        self.assertEqual(x,old[k])
                    else:
                        self.assertAlmostEqual(x,float(old[k]),places=10)
        self.assertEqual(len(tables['comparison']),108)
        for design in ('natural','classmed'):
            panel = [r for r in tables['comparison'] if r['design']==design and r['cohort']=='combined']
            self.assertEqual(len(panel),18)
            self.assertTrue(all(r['runs']==20 for r in panel))
            combined = [r for r in tables['cover_summary'] if r['design']==design and
                        r['cohort']=='combined' and r['arm']=='full']
            self.assertEqual(len(combined),1)
            self.assertEqual(combined[0]['all_strict'],20)

    def test_counterexamples(self):
        for field,value in [('design','classmed'),('acc',1.05),('auc',.5),('split','validation'),
                            ('prior',[.1]*7),('eval_counts',[400])]:
            with self.assertRaises(ValueError):
                validate(dict(self.full[0],**{field:value}),'natural')
        r = deepcopy(self.full[0])
        r['config']['penalties'][1]['direction'] = .0001
        with self.assertRaises(ValueError):
            validate(r,'natural')
        r = deepcopy(self.full[0])
        r['layers'][1]['net_r'] = float('nan')
        with self.assertRaises(ValueError):
            validate(r,'natural')
        for rows in (self.full[1:],self.full[1:]+[self.full[1]]):
            with self.assertRaises(ValueError):
                groups(rows,{'full':SEEDS})
        old = read(self.out/'v7_pair_natural.jsonl')
        old[1]['soft_weight'] = .7
        with self.assertRaises(ValueError):
            paired(old,self.full,'natural')

    def test_commands(self):
        for verify in (True,False):
            cmds = list(commands(Path('data'),Path('runs/v7'),verify))
            self.assertEqual(cmds[-1][2],'experiments.v7_audit')
            self.assertTrue(all(cmd[-2:]==['--out','runs/v7'] for cmd in cmds))
            if verify:
                self.assertTrue(all('--summary' in cmd for cmd in cmds[:-1]))
            else:
                self.assertIn('experiments.v7_geometric',{cmd[2] for cmd in cmds})
