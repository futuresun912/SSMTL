import unittest
import torch

from ssmtl.deep import SoftSharingMLP, Penalty
from ssmtl.depth import LayerPenalty, DepthAdam, layer_penalty
from ssmtl.blocks import BlockAdam
from ssmtl.proximal import diagonal_prox
from experiments.v7_cover import PENALTIES


class Blocks(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(700)
            self.net = SoftSharingMLP(4,3,hidden=(5,)).double()
        self.pen = (LayerPenalty(.02,.015,.07,.033),)*2
        self.rates = (.003,.006)

    def test_matches_four_table_terms(self):
        m = self.net
        actual = sum(layer_penalty(w,p) for w,p in zip(m.weights,PENALTIES['table']))
        torch.testing.assert_close(actual,m.penalty(Penalty(1.e-6,1.e-5,2.)))
        for terms in PENALTIES.values():
            self.assertTrue(all(p.direction==0. for p in terms))

    def test_diagonal_parity(self):
        from copy import deepcopy
        a = self.net
        b = deepcopy(a)
        ref = DepthAdam(a,self.pen,self.rates)
        block = BlockAdam(b,self.pen,self.rates,('diagonal',)*2)
        x = torch.eye(4,dtype=torch.float64)
        for i in range(5):
            for m,opt in [(a,ref),(b,block)]:
                opt.zero_grad(set_to_none=True)
                (m(x)-i*.1).square().mean().backward()
                opt.step()
            for v,w in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(v,w,rtol=0,atol=0)

    def test_exact_preconditioned_step(self):
        from copy import deepcopy
        for mode,dims,shape in [('neuron',(2,),(3,5,1)),('shared',(0,2),(1,5,1)),
                                ('layer',(0,1,2),(1,1,1))]:
            m = deepcopy(self.net)
            w = m.weights[0]
            gain = torch.linspace(.2,2.,15,dtype=w.dtype).reshape(3,5,1)
            opt = BlockAdam(m,self.pen,self.rates,(mode,'diagonal'),[gain,None])
            loss = w.square().sum()
            # The row and entry terms enter once, through the prox below.
            task = LayerPenalty(.02,.015,0.,0.)
            g, = torch.autograd.grad(loss+layer_penalty(w,task),w,retain_graph=True)
            step = self.rates[0]*gain/(g.square().mean(dims,keepdim=True).sqrt()+1.e-8)
            expected = diagonal_prox(w-g*step,step.reciprocal().expand_as(w),.033,.07)
            loss.backward()
            opt.step()
            torch.testing.assert_close(expected,w,atol=1.e-11,rtol=1.e-10)
            self.assertEqual(tuple(opt.state[w]['v'].shape),shape)

    def test_invalid_block_settings(self):
        modes = ['shared','neuron']
        bad = torch.ones(3,5,1,dtype=torch.float64)
        for gains in ([],[bad], [bad.float(),None], [bad[:1],None],
                      [bad*0,None],[bad*float('inf'),None]):
            with self.assertRaises(ValueError):
                BlockAdam(self.net,self.pen,self.rates,modes,gains)
        for wrong in ([], ['bad','shared']):
            with self.assertRaises(ValueError):
                BlockAdam(self.net,self.pen,self.rates,wrong)
