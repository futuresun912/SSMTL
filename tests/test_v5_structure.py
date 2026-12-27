import unittest
import torch
import numpy as np

from ssmtl.deep import SoftSharingMLP, Penalty
from ssmtl.depth import DepthAdam, LayerPenalty, layer_penalty, _task_gradient
from ssmtl.proximal import ProximalAdam
from experiments.v2_summary import ROOT, read
from experiments.v5_structure import ARMS, fit
from experiments.v5_structure_summary import aggregate


class DirectionTests(unittest.TestCase):
    def test_extension_and_paper_penalty(self):
        net = SoftSharingMLP(9, 4, (5, 7, 3)).double()
        cost = sum(layer_penalty(w,p) for w,p in zip(net.weights, ARMS['table']))
        torch.testing.assert_close(cost, net.penalty(Penalty(1e-6, 1e-5)), atol=1e-12, rtol=0)
        p = LayerPenalty(0,0,0,0,1)
        w = torch.tensor([[[1.,-1.]], [[0.,0.]], [[4.,-4.]]], dtype=torch.float64)
        self.assertAlmostEqual(float(layer_penalty(w,p)), 0.)
        w[-1].neg_()
        self.assertGreater(float(layer_penalty(w,p)), 0.)

    def test_directional_linearization(self):
        net = SoftSharingMLP(9, 4, (5, 7, 3)).double()
        p = LayerPenalty(.2, .5, .7, .2, 3.)
        w = net.weights[0]
        exact, = torch.autograd.grad(layer_penalty(w,p), w)
        analytic = _task_gradient(w, net.incidence, p) + p.entry*w.sign()
        analytic += (p.row+p.direction)*w/w.norm(dim=2,keepdim=True)
        torch.testing.assert_close(analytic, exact, atol=1e-12, rtol=0)
        grad = _task_gradient(torch.zeros_like(w), net.incidence, p)
        torch.testing.assert_close(grad, torch.zeros_like(w))

    def test_matches_proximal_adam_in_table_mode(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(151)
            a = SoftSharingMLP(9,4,(5,7,3)).double()
            b = SoftSharingMLP(9,4,(5,7,3)).double()
            b.load_state_dict(a.state_dict())
            opt = DepthAdam(a, ARMS['table'], [.003]*4)
            ref = ProximalAdam(b, Penalty(1e-6,1e-5), lr=.003)
            for _ in range(3):
                z = torch.randn(10,9,dtype=torch.float64)
                for o in (opt,ref):
                    o.zero_grad(set_to_none=True)
                a(z).square().mean().backward()
                (b(z).square().mean()+ref.task_penalty()).backward()
                ref.step()
                opt.step()
                for x,y in zip(a.parameters(), b.parameters()):
                    torch.testing.assert_close(x,y,atol=1e-11,rtol=1e-10)

    def test_isolation_and_validation(self):
        with self.assertRaises(ValueError):
            LayerPenalty(0.,-1.,0.,0.)
        with self.assertRaises(ValueError):
            DepthAdam(SoftSharingMLP(3,4), ARMS['table'], [1.]*2)
        x = np.random.default_rng(23).normal(size=(80,54)).astype(np.float32)
        y = np.arange(len(x)) % 7
        state = torch.random.get_rng_state()
        a,_ = fit(x,y,340,ARMS['full'],epochs=1)
        b,_ = fit(x,y,340,ARMS['full'],epochs=1)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        for u,v in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(u,v)


class StructureArchive(unittest.TestCase):
    def test_every_block(self):
        for suffix in ('','_dev','_replication','_sensitivity'):
            name = 'v5_structure'+suffix
            raw = read(ROOT/'results'/(name+'.jsonl'))
            ref = read(ROOT/'results'/(name+'_summary.csv'))
            got = aggregate(raw, suffix)
            self.assertEqual(len(got),len(ref))
            for x,y in zip(got,ref):
                self.assertEqual(x.keys(),y.keys())
                self.assertEqual(x['variant'],y['variant'])
                for k in x.keys()-{'variant'}:
                    self.assertAlmostEqual(x[k],float(y[k]),places=11)
            with self.assertRaises(ValueError):
                aggregate(raw+[raw[0]],suffix)
            with self.assertRaises(ValueError):
                aggregate(raw[1:],suffix)
