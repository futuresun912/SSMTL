"""Check matrix reuse, stability of zeros and matched component/timing panels."""
from copy import deepcopy
import unittest

import numpy as np

from ssmtl import Problem, fit_hybrid
from ssmtl.hybrid import _data_operator
from experiments import v8_base as replay
from experiments.v2_summary import ROOT, read


class MatrixReuse(unittest.TestCase):
    def test_shared_and_fallbacks(self):
        rng = np.random.default_rng(81)
        x = rng.normal(size=(40,8))
        for xs in ([x,x.copy(),x], [x,x+np.eye(*x.shape)], [x.T,x.T]):
            ys = [rng.normal(size=len(a)) for a in xs]
            a,b = Problem(xs,ys),replay.SharedProblem(xs,ys)
            for rho in (.1,.1,.4):
                ref = a.fit(rho=rho,tol=1.e-7)
                fast = b.fit(rho=rho,tol=1.e-7)
                np.testing.assert_allclose(fast.components_,ref.components_,atol=1.e-10,rtol=0)
                np.testing.assert_array_equal(fast.coef_==0,ref.coef_==0)
                self.assertEqual(fast.n_iter_,ref.n_iter_)

    def test_batched_hybrid(self):
        rng = np.random.default_rng(82)
        for sizes in ((20,21,22),(10,10,90)):
            x = [rng.normal(size=(n,14)) for n in sizes]
            p = Problem(x,[rng.normal(size=n) for n in sizes])
            g0,l0 = _data_operator(p)
            g1,l1 = _data_operator(p,batched=True)
            w = rng.normal(size=(p.p,p.m))
            self.assertEqual(l0,l1)
            np.testing.assert_allclose(g1(w),g0(w),rtol=0,atol=1.e-12)
            a,_ = fit_hybrid(p)
            b,_ = fit_hybrid(p,batched=True)
            np.testing.assert_allclose(a.components_,b.components_,rtol=0,atol=1.e-10)
            self.assertEqual(a.n_iter_,b.n_iter_)

    def test_kernel_reuse(self):
        rng = np.random.default_rng(83)
        raw = [([rng.normal(size=(n,8)) for n in ns],
                [rng.normal(size=n) for n in ns]) for ns in ((10,14),(5,6),(6,8))]
        ref,signal = replay.geometry('isolet',raw)
        fast,other = replay.isolet(raw)
        np.testing.assert_allclose(signal,other,atol=1.e-10)
        for (xs,ys),(xt,yt) in zip(ref,fast):
            for a,b in zip(xs+ys,xt+yt):
                np.testing.assert_allclose(a,b,atol=1.e-10)
        raw[2][0][0][:] = 0.
        unmoved,ev = replay.isolet(raw)
        np.testing.assert_allclose(signal,ev,atol=1.e-10)
        for a,b in zip(fast[0][0],unmoved[0][0]):
            np.testing.assert_array_equal(a,b)


class Artifacts(unittest.TestCase):
    def test_matched_pairs(self):
        out = ROOT/'results'
        models = replay.full_models(out)
        self.assertEqual(set(models),set(replay.DATASETS))
        for name,rows in models.items():
            self.assertEqual(tuple(r['seed'] for r in rows),replay.SEEDS)
            if name not in replay.DEEP:
                self.assertTrue(all(r['changed_support']==0 and r['h']==2 for r in rows))
        for tag,table in zip(('summary','timing','components'),replay.summarize(out)):
            archived = read(out/f'v8_base_{tag}.csv')
            self.assertEqual(len(archived),len(table))
            for r,a in zip(archived,table):
                self.assertEqual(r.keys(),a.keys())
                for k,x in a.items():
                    if isinstance(x,str):
                        self.assertEqual(x,r[k])
                    else:
                        self.assertAlmostEqual(x,float(r[k]),places=11)

    def test_invalid_match(self):
        r = read(replay.path(ROOT/'results','rf1'))[0]
        for k,v in [('changed_support',1),('reference_converged',0),('feature_error',1.),
                    ('prediction_error',np.nan),('reference_steps',0),('total_cpu',0),
                    ('fast_first',not r['fast_first'])]:
            with self.assertRaises(ValueError):
                replay.validate_pair({**r,k:v})
        bad = deepcopy(r)
        bad['reference']['total_wall'] = np.inf
        with self.assertRaises(ValueError):
            replay.validate_pair(bad)

    def test_voice_selection(self):
        out = ROOT/'results'
        panel = replay.voice_panel(out)
        self.assertEqual(tuple(r['seed'] for r in panel['selected']),replay.VOICE_TEST)
        self.assertFalse(set(replay.VOICE_TEST)&set(replay.SEEDS))
        self.assertFalse(set(replay.VOICE_TEST)&set(replay.VOICE_DEV))
        dev = read(out/'v8_voice_dev.csv')
        for bad in (dev[:-1],dev[:-1]+[dev[0]],dev[:-1]+[{**dev[-1],'nmse':0.}]):
            with self.assertRaises(ValueError):
                replay.select_voice(bad)
        choice = replay.select_voice(dev)
        self.assertTrue(all((r['blend'],r['index'])==choice for r in replay.voice_models(out)))
        for stored,r in zip(read(out/'v8_voice_summary.csv'),replay.voice_summary(out),strict=True):
            for k,x in r.items():
                if isinstance(x,str):
                    self.assertEqual(stored[k],x)
                else:
                    self.assertAlmostEqual(float(stored[k]),x,places=10)
