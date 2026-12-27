import unittest
import torch
from ssmtl.deep import SoftSharingMLP
from ssmtl.compact import pack
from experiments.v4_deep import conditional, predict


class PackedTests(unittest.TestCase):
    def test_constant_bias_folding_and_disconnected_paths(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(178)
            m = SoftSharingMLP(4,3,(7,5,3)).double()
            m.weights[0][:,:2] = 0.
            m.biases[0][:,0,0] = -.5
            m.biases[0][:,0,1] = .5
            m.weights[0][1] = 0.
            m.weights[1][2,0,2:] = 0.
            m.weights[2][0,:,2:] = 0.
            m.weights[3][:,:,1:] = 0.
            sample = torch.randn(3,15,4,dtype=torch.double)
            expected = m(sample)
            net = pack(m)
            torch.testing.assert_close(net(sample), expected, atol=1.e-12, rtol=1.e-12)
            torch.testing.assert_close(net(sample[0]), m(sample[0]))
            self.assertLess(sum(b.numel() for b in net.buffers()),
                            sum(p.numel() for p in m.parameters()))
            m.weights[-1].zero_()
            torch.testing.assert_close(net(sample), expected)
            with self.assertRaises(ValueError):
                net(sample[:2])

    def test_all_constant_and_no_hidden(self):
        for widths in [(),(2,3)]:
            m = SoftSharingMLP(5,3,widths)
            with torch.no_grad():
                m.weights[0].zero_()
            x = torch.randn(7,5)
            torch.testing.assert_close(pack(m)(x),m(x))

    def test_conditional_probability_and_views(self):
        m = SoftSharingMLP(4,3,(5,))
        x = torch.randn(5, 10, 4)
        logits = predict(m, x)
        torch.testing.assert_close(logits,.5*m(x[0])+.125*sum(m(t) for t in x[1:]))
        p = logits.double().sigmoid()
        one = torch.stack([p[:,i]*(1-p[:,[j for j in range(3) if j!=i]]).prod(1)
                           for i in range(3)],dim=1)
        torch.testing.assert_close(conditional(logits.double()).exp()/2,
                                   one/one.sum(1,keepdim=True))
