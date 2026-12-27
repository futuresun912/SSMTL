"""Adaptive-metric sparse-group updates for the SSMTLt feature terms."""
from math import isfinite

import torch

from .deep import Penalty
from .gengl_torch import deep_penalty


@torch.no_grad()
def diagonal_prox(x, metric, l1, group, *, max_iter=20):
    """Solve the sparse-group proximal problem along the last axis.

    Minimize .5 sum H_i (u_i-x_i)^2 + l1 ||u||_1 + group ||u||_2.
    Inputs x and H=metric must be finite float32/64 tensors of equal
    shape. The diagonal H is strictly positive. This is an optimizer
    update, not a differentiable layer.
    """
    if (x.shape != metric.shape or x.dtype != metric.dtype or x.device != metric.device
            or x.dtype not in (torch.float32, torch.float64) or not x.ndim or not x.numel()
            or not isfinite(l1) or not isfinite(group) or min(l1, group) < 0
            or not isinstance(max_iter, int) or max_iter < 1):
        raise ValueError("Incompatible proximal input, penalty, or iteration limit")
    if not (x.isfinite().all() and metric.isfinite().all() and (metric > 0).all()):
        raise ValueError("Expected finite input and positive finite diagonal")
    return _solve(x, metric, l1, group, max_iter)


def _solve(x, h, l1, group, max_iter=20):
    # Exact row support follows directly from the subgradient at zero.
    if not group:
        return x.sign() * (x.abs() - l1/h).clamp_min_(0.)
    a = x * h
    a = a.sign() * (a.abs() - l1).clamp_min_(0.)
    norm = a.norm(dim=-1, keepdim=True)
    active = norm > group
    # The root satisfies ||a / (rH + group)||_2 = 1. Newton on the
    # reciprocal norm starts at a lower bound and approaches from below.
    r = (norm-group).clamp_min_(0.) / h.amax(dim=-1, keepdim=True)
    tol = 16*torch.finfo(x.dtype).eps
    for _ in range(max_iter):
        denom = h*r + group
        direction = a/denom
        q = direction.square()
        t = q.sum(dim=-1, keepdim=True)
        if not ((t-1).abs().gt(tol) & active).any():
            return direction * r
        slope = (q*h/denom).sum(dim=-1, keepdim=True)
        change = t*(t.sqrt()-1)/slope.masked_fill_(~active, 1.)
        r = (r+change).masked_fill_(~active, 0.)
    raise RuntimeError("Sparse-group Newton solve did not reach tolerance")


class ProximalAdam(torch.optim.Adam):
    """Apply the feature terms in the Adam metric immediately after each step.

    Backpropagate the data loss plus optimizer.task_penalty() only. The
    two feature penalties enter the proximal update, once per minibatch.
    Biases use ordinary Adam. No supports are permanently masked.
    """
    def __init__(self, model, reg=Penalty(), lr=.001, *, origin=1):
        if origin not in (0, 1) or not isfinite(lr) or lr <= 0:
            raise ValueError("Expected origin 0 or 1 and a positive learning rate")
        if any(w.ndim != 3 or w.dtype not in (torch.float32, torch.float64)
               for w in model.weights):
            raise ValueError("Expected float32/64 weights [task, output, input]")
        super().__init__(model.parameters(), lr=lr)
        self.weights = tuple(model.weights)
        self.reg = reg
        self.origin = origin

    def task_penalty(self):
        """Task clustering terms of Table 1, with first-order derivatives."""
        return deep_penalty(self.weights, self.reg.gamma1, 0., self.reg.phi,
                            origin=self.origin, analytic=True)

    @torch.no_grad()
    def step(self, closure=None):
        loss = super().step(closure)
        if self.reg.gamma2:
            params = self.param_groups[0]
            for level, w in enumerate(self.weights, self.origin):
                if w.grad is None:
                    continue
                state = self.state[w]
                bias = 1.-params["betas"][1]**state["step"].item()
                metric = (state["exp_avg_sq"]/bias).sqrt().add_(params["eps"]).div_(params["lr"])
                s = self.reg.phi**level
                w.copy_(_solve(w, metric, self.reg.gamma2/s, self.reg.gamma2*s))
        return loss
