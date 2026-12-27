"""Autograd implementation of tensor GenGL and Table 1 soft sharing."""
from functools import lru_cache
import math
import torch
from .gengl import ssmtl_terms


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _incidence(n, device, dtype):
    i, j = torch.triu_indices(n, n, 1, device=device)
    a = torch.eye(n, device=device, dtype=dtype)
    return a[i] - a[j]


def _cost(norm, gamma, mu):
    u = gamma*norm
    if mu is None:
        return u.sum()
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError("Expected a positive smoothing scale")
    return torch.where(u <= mu, .5*u.square()/mu, u-.5*mu).sum()


def deep_penalty(weights, gamma1, gamma2, phi=2., *, origin=1, mode="full", mu=None, analytic=False):
    """Fused evaluation of the four terms on [task, output, input] layers.

    Reuse one projected difference and one set of neuron norms per layer.
    No network biases enter the penalty. analytic=True saves only a reduced
    first derivative per layer for the unsmoothed float32/float64 objective.
    Use the default autograd path for higher derivatives or smoothing.
    """
    if origin not in (0, 1):
        raise ValueError("Use origin 1 (paper) or 0 (legacy demo)")
    total = None
    for level, w in enumerate(weights, origin):
        if w.ndim != 3 or min(w.shape) < 1 or not w.is_floating_point():
            raise ValueError("Expected task, output and input dimensions")
        terms = ssmtl_terms(3, gamma1, gamma2, phi, level, mode)
        if total is None:
            total = w.new_zeros(())
        if analytic:
            if mu is not None or w.dtype not in (torch.float32, torch.float64):
                raise ValueError("Analytic mode requires unsmoothed float32/float64 data")
            coeff = {t.modes: t.gamma for t in terms}
            args = [coeff.get(t.modes, 0.) for t in ssmtl_terms(3, 1., 1.)]
            total = total + _Layer.apply(w, *args)
            continue
        if not terms:
            total = total + 0.*w.sum()
        neuron = None
        for term in terms:
            if term.modes[-1] == "F2":
                if neuron is None:
                    d = _incidence(len(w), w.device, w.dtype) @ w.flatten(1)
                    neuron = d.view(len(d), *w.shape[1:]).norm(dim=2)
                norm = neuron.norm(dim=1) if term.modes[1] == "C" else neuron
            else:
                norm = w.norm(dim=2) if term.modes[0] == "C" else w.abs()
            total = total + _cost(norm, term.gamma, mu)
    if total is None:
        raise ValueError("Expected at least one layer")
    return total


def tensor_penalty(x, terms, mu=None):
    """Generic Eqs. (7)–(9) on the original axis order, with torch autograd."""
    if not x.is_floating_point() or not x.ndim or min(x.shape) == 0:
        raise ValueError("Expected a nonempty real floating-point tensor")
    value = x.sum()*0.
    for term in terms:
        if len(term.modes) != x.ndim:
            raise ValueError("Use one selector per axis")
        u, axes = x, []
        for axis, mode in enumerate(term.modes):
            if isinstance(mode, str):
                if mode == 'C':
                    axes.append(axis)
                elif mode in ('F2', 'F2_all'):
                    n = u.size(axis)
                    if mode == 'F2':
                        i, j = torch.triu_indices(n, n, 1, device=x.device)
                    else:
                        idx = torch.arange(n, device=x.device)
                        i, j = idx.repeat_interleave(n), idx.repeat(n)
                    u = u.index_select(axis, i) - u.index_select(axis, j)
            else:
                mat = torch.as_tensor(mode, device=x.device, dtype=x.dtype)
                if mat.shape[1] != u.size(axis):
                    raise ValueError("Contrast width does not match axis")
                u = (u.movedim(axis, -1) @ mat.T).movedim(-1, axis)
        if term.squared:
            value = value + term.gamma*u.square().sum()
        else:
            norm = torch.linalg.vector_norm(u, dim=tuple(axes)) if axes else u.abs()
            value = value + _cost(norm, term.gamma, mu)
    return value


class _Layer(torch.autograd.Function):
    """Store a weight-sized derivative instead of a graph over every task pair."""
    @staticmethod
    def forward(ctx, x, net, row, unit, entry):
        w = x.contiguous()
        _, outputs, inputs = w.shape
        r = w.norm(dim=2)
        value = row*r.sum() + entry*w.abs().sum()
        # A zero group gets the zero subgradient, also for shared initialization.
        scale = (row/r).masked_fill_(r == 0, 0.)
        grad = w.sign().mul_(entry).addcmul_(w, scale[..., None])
        if net or unit:
            incidence = _incidence(len(w), w.device, w.dtype)
            pairs = incidence @ w.flatten(1)
            delta = pairs.view(len(pairs), outputs, inputs)
            u = delta.norm(dim=2)
            v = u.norm(dim=1)
            value = value + net*v.sum() + unit*u.sum()
            multiplier = ((net/v).masked_fill_(v == 0, 0.)[:, None] +
                          (unit/u).masked_fill_(u == 0, 0.))
            delta.mul_(multiplier[..., None])
            grad.flatten(1).addmm_(incidence.T, pairs)
        ctx.save_for_backward(grad)
        return value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        return grad_output * ctx.saved_tensors[0], None, None, None, None


@torch.no_grad()
def add_task_grad_(weights, gamma1, phi=2., *, origin=1):
    """Accumulate the two Table 1 task subgradients into existing data gradients.

    Call once after backpropagation, before stepping the proximal optimizer.
    Use unscaled gradients and float32 or float64 parameters. This first-order
    path needs neither an objective value nor a saved derivative graph. Tied
    pairs get the minimum-norm subgradient zero for each vanishing norm.
    """
    weights = tuple(weights)
    if (not weights or origin not in (0, 1) or not math.isfinite(gamma1) or
            gamma1 < 0 or not math.isfinite(phi) or phi <= 0):
        raise ValueError("Expected nonempty layers, nonnegative gamma1 and positive phi")
    if not gamma1:
        return
    # Validate all layers before modifying any gradient.
    scales = [phi**l for l in range(origin, origin+len(weights))]
    for w, s in zip(weights, scales):
        if (w.ndim != 3 or min(w.shape) < 1 or w.dtype not in (torch.float32, torch.float64)
                or w.grad is None or w.grad.is_sparse or w.grad.requires_grad
                or not s or not math.isfinite(s)):
            raise ValueError("Expected [T,O,I] float weights with dense first-order gradients")
    for w, s in zip(weights, scales):
        if len(w) < 2:
            continue
        incidence = _incidence(len(w), w.device, w.dtype)
        pairs = incidence @ w.flatten(1)
        delta = pairs.view(-1, *w.shape[1:])
        unit = delta.norm(dim=2)
        net = unit.norm(dim=1)
        factors = ((gamma1*s/unit).masked_fill_(unit == 0, 0.) +
                   (gamma1/s/net).masked_fill_(net == 0, 0.)[:, None])
        delta.mul_(factors[:, :, None])
        if w.grad.is_contiguous():
            w.grad.view(len(w), -1).addmm_(incidence.T, pairs)
        else:
            w.grad.add_((incidence.T @ pairs).view_as(w))
