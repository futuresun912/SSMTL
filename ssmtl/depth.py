"""Layer-dependent SSMTLt with optional scale-tolerant direction sharing."""
from dataclasses import dataclass
from math import isfinite
import torch
from torch.nn import functional as F

from .proximal import _solve


@dataclass(frozen=True)
class LayerPenalty:
    """Four GenGL coefficients and a nonnegative directional extension."""
    network: float
    neuron: float
    row: float
    entry: float
    direction: float = 0.

    def __post_init__(self):
        if any(not isfinite(x) or x < 0. for x in vars(self).values()):
            raise ValueError('Penalties must be nonnegative and finite')


def layer_penalty(w, p):
    """Evaluate the unsmoothed penalty on [task, neuron, input]."""
    i, j = torch.triu_indices(len(w), len(w), 1, device=w.device)
    distance = (w[i] - w[j]).norm(dim=-1)
    rows = w.norm(dim=-1).sum()
    gap = rows - w.sum(0).norm(dim=-1).sum()
    return (p.network*distance.norm(dim=-1).sum() + p.neuron*distance.sum()
            + p.row*rows + p.entry*w.abs().sum() + p.direction*gap)


def _task_gradient(w, incidence, p):
    """Linearize both task terms and the concave part of the direction term.

    The remaining convex sum of row norms has coefficient row + direction.
    Choose the zero subgradient of a norm at its origin.
    """
    if p.network or p.neuron:
        pairs = incidence @ w.flatten(1)
        delta = pairs.view(len(pairs), *w.shape[1:])
        unit = delta.norm(dim=2)
        layer = unit.norm(dim=1)
        a = (p.network / layer).masked_fill_(layer == 0, 0.)
        b = (p.neuron / unit).masked_fill_(unit == 0, 0.)
        delta.mul_((a[:, None] + b)[:, :, None])
        grad = (incidence.T @ pairs).view_as(w)
    else:
        grad = torch.zeros_like(w)
    if p.direction:
        pooled = w.sum(0, keepdim=True)
        grad.add_(F.normalize(pooled, dim=2, eps=torch.finfo(w.dtype).tiny),
                  alpha=-p.direction)
    return grad


class DepthAdam(torch.optim.Optimizer):
    """Proximal Adam for SoftSharingMLP with one parameter group per layer.

    Backpropagate the prediction loss only. The step handles all regularizers.
    Biases use ordinary Adam. Coefficients are fixed throughout optimization.
    """
    def __init__(self, model, penalties, rates):
        if len(model.weights) != len(penalties) or len(rates) != len(penalties):
            raise ValueError('Need one penalty and learning rate for each layer')
        if any(not isinstance(p, LayerPenalty) for p in penalties):
            raise TypeError('Expected LayerPenalty values')
        if any(not isfinite(r) or r <= 0. for r in rates):
            raise ValueError('Use positive finite learning rates')
        if any(w.dtype not in (torch.float32, torch.float64) for w in model.weights):
            raise ValueError('Use float32 or float64 weights')
        self.penalties = tuple(penalties)
        self.incidence = model.incidence
        groups = [dict(params=[w, b], lr=rate)
                  for w, b, rate in zip(model.weights, model.biases, rates)]
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group, p in zip(self.param_groups, self.penalties):
            weight, bias = group['params']
            for w in (weight, bias):
                if w.grad is None:
                    continue
                st = self.state[w]
                if not st:
                    st.update(step=0, m=torch.zeros_like(w), v=torch.zeros_like(w))
                st['step'] += 1
                t = st['step']
                grad = w.grad
                if w is weight:
                    grad = grad + _task_gradient(w, self.incidence, p)
                st['m'].lerp_(grad, .1)
                st['v'].lerp_(grad.square(), .001)
                step = group['lr'] / ((st['v'] / (1 - .999**t)).sqrt() + 1e-8)
                w.addcmul_(st['m'], step, value=-1 / (1 - .9**t))
                if w is weight and (p.entry or p.row or p.direction):
                    w.copy_(_solve(w, step.reciprocal(), p.entry, p.row + p.direction))
        return loss
