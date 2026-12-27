import unittest

import torch

from ssmtl.gengl_torch import add_task_grad_, deep_penalty


class TaskGradient(unittest.TestCase):
    def test_fused_gradient_on_tied_and_noncontiguous_rows(self):
        for dtype in (torch.float, torch.double):
            for origin in (0,1):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(9)
                    params = []
                    for d in (3,6,8):
                        w = torch.randn(5,d,4,dtype=dtype).transpose(1,2)
                        w[1] = w[0]
                        w[:,1] = 0.
                        params.append(w.requires_grad_())
                    (sum((w.sin()**2).sum() for w in params)).backward()
                    before = [w.grad.clone() for w in params]
                    extra = torch.autograd.grad(deep_penalty(params,.05,0.,3.,origin=origin), params)
                    add_task_grad_(params,.05,3.,origin=origin)
                    for w,v,g in zip(params,before,extra):
                        torch.testing.assert_close(w.grad,v+g)
                    self.assertFalse(params[0].grad.is_contiguous())

    def test_no_partial_update_or_zero_division(self):
        a = torch.zeros(3,4,5,requires_grad=True)
        b = a.detach().clone().requires_grad_()
        a.grad = torch.ones_like(a)
        for args in (([a,b], .1),([a], -.01), ([], .1),([a],float('inf'))):
            with self.assertRaises(ValueError):
                add_task_grad_(*args)
            torch.testing.assert_close(a.grad,torch.ones_like(a))
        add_task_grad_([a],.1)
        torch.testing.assert_close(a.grad, torch.ones_like(a))
        add_task_grad_([a,b],0.)
        self.assertIsNone(b.grad)
