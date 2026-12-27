"""Export physically smaller per-task MLPs from a sparse SoftSharingMLP."""
import torch
from torch import nn


class CompactSubnets(nn.Module):
    """Preserve the [N,D] or [tasks,N,D] input convention and emit [N,tasks] logits."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        if x.ndim == 2:
            return torch.cat([net(x) for net in self.nets], dim=1)
        if x.ndim == 3 and x.size(0) == len(self.nets):
            return torch.cat([net(view) for net, view in zip(self.nets, x)], dim=1)
        raise ValueError('Expected [N,D] or [tasks,N,D]')


@torch.no_grad()
def compact(model, *, drop_empty=True):
    """Drop genuinely redundant units, keeping any constant with a nonzero bias.

    Pass drop_empty=False for the equivalent full-width timing control.
    This function reduces matrix dimensions. It makes no claim of faster
    inference than a batched dense implementation on any specific hardware.
    """
    nets = []
    for task in range(model.tasks):
        weights = [w[task] for w in model.weights]
        biases = [b[task, 0] for b in model.biases]
        inputs = torch.ones(weights[0].size(1), dtype=torch.bool, device=weights[0].device)
        modules = []
        for layer, (w, b) in enumerate(zip(weights, biases)):
            last = layer == len(weights) - 1
            if not last and drop_empty:
                relevant = weights[layer+1].ne(0).any(0)
                active = w[:, inputs].ne(0).any(1) | b.ne(0)
                outputs = relevant & active
                if not outputs.any():
                    # Constant subnet. Keep one representative so the following
                    # layers retain valid dimensions. The discarded outputs are
                    # zero or disconnected and cannot contribute.
                    outputs[0] = True
            else:
                outputs = torch.ones_like(b, dtype=torch.bool)
            weight = w[outputs][:, inputs]
            # Construct on meta to avoid random initialization changing the RNG.
            linear = nn.Linear(weight.size(1), weight.size(0), device='meta')
            linear.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
            linear.bias = nn.Parameter(b[outputs].detach().clone(), requires_grad=False)
            modules.append(linear)
            if not last:
                modules.append(nn.LeakyReLU())
            inputs = outputs
        nets.append(nn.Sequential(*modules))
    return CompactSubnets(nets).eval()


@torch.no_grad()
def compact_info(model, sample):
    """Validate on training inputs and report the size of physically dense subnets."""
    smaller = compact(model)
    expected = model(sample)
    got = smaller(sample)
    torch.testing.assert_close(got, expected, rtol=1.e-4, atol=5.e-5)
    dense_params = sum(w.numel() for w in model.parameters())
    compact_params = sum(w.numel() for w in smaller.parameters())
    return dict(original_parameters=dense_params, compact_parameters=compact_params,
                parameter_reduction=1-compact_params/dense_params,
                compact_max_logit_difference=(expected-got).abs().max().item())
