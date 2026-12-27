"""Train-only patient-specific kernel geometry and archived matched scores."""
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from experiments.v6_voice import evidence, geometry, mapping, read, select, summarize

RESULTS = Path(__file__).resolve().parents[1]/'results'


class VoiceMetric(unittest.TestCase):
    def test_profile_against_dense_inverse(self):
        rng = np.random.default_rng(55)
        x, y = rng.normal(size=(20,4)), rng.normal(size=20)
        gains = rng.uniform(.1,1.,(5,4))
        scores = evidence(x,y,gains)
        for i,g in enumerate(gains):
            z = x*g
            k = .4*z@z.T+.6*np.exp(-cdist(z,z,'sqeuclidean'))+.012*20*np.eye(20)
            inv = np.linalg.inv(k)
            alpha = inv.sum(1)
            proj = inv-np.outer(alpha,alpha)/alpha.sum()
            value = np.linalg.slogdet(k)[1]+np.log(alpha.sum())+19*np.log(y@proj@y)
            self.assertAlmostEqual(-.5*value,scores[i],places=11)
        np.testing.assert_allclose(softmax(scores),softmax(evidence(x,3*y+8,gains)),atol=1.e-11)
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            evidence(x,y,gains)

    def test_holdout_immunity(self):
        rng = np.random.default_rng(56)
        def data(n):
            return ([rng.lognormal(size=(n,16)) for _ in range(4)],
                    [rng.normal(size=n) for _ in range(4)])
        tr,va,te = data(15),data(7),data(7)
        before = geometry([tr,va,te])
        after = geometry([tr,data(7),data(8)])
        for a,b in zip(before[1:],after[1:]):
            np.testing.assert_array_equal(a,b)
        a,b = (mapping(g,.55,rank=12) for g in (before,after))
        for x,z in zip(a[0][0],b[0][0]):
            np.testing.assert_allclose(x,z,atol=1.e-12)
        x = before[0][0][0][0]*before[2][0]
        y = before[0][0][1][0]
        k = .4*(x@x.T)+.6*np.exp(-cdist(x,x,'sqeuclidean'))
        errors = []
        for i in range(len(y)):
            mask = np.arange(len(y)) != i
            g = k[mask][:,mask]+.012*len(y)*np.eye(mask.sum())
            p = np.linalg.solve(g,np.ones(mask.sum()))
            mu = (p@y[mask])/p.sum()
            pred = mu+k[i,mask]@np.linalg.solve(g,y[mask]-mu)
            errors.append((y[i]-pred)**2)
        self.assertAlmostEqual(np.mean(errors),before[3][0],places=11)
        with self.assertRaises(ValueError):
            mapping(before,-.25)

    def test_archive(self):
        dev = read(RESULTS/'v6_voice_dev.csv')
        preset = select(dev)
        with self.assertRaises(ValueError):
            select([dict(dev[0],nmse=0.)]+dev[1:])
        rows = read(RESULTS/'v6_voice.csv')
        summary = summarize(rows,preset)
        ref = read(RESULTS/'v6_voice_summary.csv')
        self.assertEqual(len(summary),len(ref))
        for arm,expected in zip(summary,ref):
            self.assertEqual(arm.keys(),expected.keys())
            for k,v in arm.items():
                if isinstance(v,str):
                    self.assertEqual(v,expected[k])
                else:
                    self.assertAlmostEqual(v,float(expected[k]),places=11)
        with self.assertRaises(ValueError):
            summarize(rows[:-1],preset)
        with self.assertRaises(ValueError):
            summarize([dict(rows[0],n_train=4684)]+rows[1:],preset)
