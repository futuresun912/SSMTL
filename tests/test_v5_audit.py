"""Recompute primary and refit claims separately from the committed split logs."""
import unittest
import numpy as np

from experiments.v5_audit import ROOT, read, summarize, refit_scores
from experiments.v2_deep import mnist_eval_views
from experiments.deep_extended import mnist_views


class Cohorts(unittest.TestCase):
    def test_archived_results(self):
        folder = ROOT/'results'
        main, deep = summarize(folder)
        refit = refit_scores(folder)
        self.assertEqual(len(main),18)
        self.assertEqual(len(refit),36)
        for name, scores in [('comparison',main),('deep_summary',deep),
                             ('refit_comparison',refit)]:
            stored = read(folder/f'v5_{name}.csv')
            self.assertEqual(len(stored),len(scores))
            for ref,row in zip(stored,scores):
                self.assertEqual(ref.keys(),row.keys())
                for k,v in row.items():
                    if isinstance(v,str):
                        self.assertEqual(ref[k],v)
                    else:
                        self.assertAlmostEqual(float(ref[k]),v,places=11)
        base = [r for r in deep if r['dataset']=='cover' and r['design']=='natural'
                and r['method']=='full'][0]
        primary = next(r for r in main if r['dataset']=='cover' and r['metric']=='auc')
        self.assertEqual(base['n_train'],1200)
        self.assertEqual(primary['mean'],base['auc'])
        self.assertNotEqual(primary['mean'],base['pooled_auc'])
        for natural, allocation in zip(refit[:18],refit[18:]):
            if natural['dataset']!='cover':
                self.assertEqual(natural['mean'],allocation['mean'])
            self.assertEqual(natural['runs'],10)

    def test_cached_mnist_basis_unchanged(self):
        rng = np.random.default_rng(107)
        x,y,z = [rng.integers(256,size=(n,784),dtype=np.uint8) for n in (165,12,10)]
        (_,), _, pca = mnist_views([x],'cpu',return_basis=True)
        a,b = mnist_eval_views(x,y,z)
        c,d = mnist_eval_views(x,y,z,basis=pca)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)
        missing,q = mnist_eval_views(x,None,z,basis=pca)
        self.assertIsNone(missing)
        np.testing.assert_array_equal(b,q)
