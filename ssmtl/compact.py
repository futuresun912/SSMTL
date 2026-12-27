"""Inference-only packing for batched LeakyReLU task networks."""
import torch
from torch import nn
from torch.nn import functional as F


class PackedMLP(nn.Module):
    """A batched network with common widths padded to the largest active task."""

    def __init__(self, layers):
        super().__init__()
        self.depth = len(layers)
        self.tasks = len(layers[0][0])
        for i, (w, b) in enumerate(layers):
            self.register_buffer(f'w{i}', w)
            self.register_buffer(f'b{i}', b)

    def forward(self, x):
        if x.ndim == 2:
            x = x.expand(self.tasks, -1, -1)
        if x.ndim != 3 or len(x) != self.tasks:
            raise ValueError('Expected shared [N,D] or task-specific [T,N,D] inputs')
        for i in range(self.depth):
            if i:
                x = F.leaky_relu(x)
            x = torch.baddbmm(getattr(self, f'b{i}'), x, getattr(self, f'w{i}').transpose(1, 2))
        return x.squeeze(-1).T


@torch.no_grad()
def pack(model):
    """Remove constant and disconnected units without changing the trained function.

    A zero incoming row with a nonzero bias produces a constant. Fold its
    actual post-activation value into the next bias before removing it.
    A backward pass then eliminates remaining units with no path to the head.
    """
    weights = [w.detach().clone() for w in model.weights]
    biases = [b.detach().clone() for b in model.biases]
    masks = []
    for i, w in enumerate(weights[:-1]):
        active = w.ne(0).any(-1)
        const = F.leaky_relu(biases[i]).masked_fill(active[:, None, :], 0.)
        biases[i+1].add_(const @ weights[i+1].transpose(1, 2))
        weights[i+1].masked_fill_(~active[:, None, :], 0.)
        masks.append(active)
    masks.append(torch.ones_like(weights[-1][:, :, 0], dtype=torch.bool))
    for i in range(len(weights)-2, -1, -1):
        masks[i] &= (weights[i+1].ne(0) & masks[i+1][:, :, None]).any(1)
    prev = torch.ones_like(weights[0][:, 0, :], dtype=torch.bool)
    width = prev.size(1)
    layers = []
    for w, b, active in zip(weights, biases, masks):
        next_width = max(1, int(active.sum(1).max()))
        new_w = w.new_zeros((len(w), next_width, width))
        new_b = b.new_zeros((len(w), 1, next_width))
        for i, (keep, use) in enumerate(zip(active, prev)):
            a = w[i][keep][:, use]
            new_w[i, :a.size(0), :a.size(1)] = a
            new_b[i, 0, :a.size(0)] = b[i, 0, keep]
        layers.append((new_w, new_b))
        width, prev = next_width, active
    return PackedMLP(layers).eval()
