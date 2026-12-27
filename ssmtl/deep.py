"""SSMTLt for independent, softly coupled one-vs-rest MLPs (Table 1)."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class Penalty:
    """gamma1 is for task differences, gamma2 for feature selection."""
    gamma1: float = 1e-6
    gamma2: float = 1e-6
    phi: float = 2.0

    def __post_init__(self):
        if not all(map(math.isfinite, (self.gamma1, self.gamma2, self.phi))) or (
                self.gamma1 < 0 or self.gamma2 < 0 or self.phi <= 0):
            raise ValueError("Require finite gamma1, gamma2 >= 0 and phi > 0")


class SoftSharingMLP(nn.Module):
    """Weights are [task, output, input]. No layers or biases are tied."""

    def __init__(self, input_dim, tasks, hidden=(50, 50, 25)):
        super().__init__()
        widths = (input_dim, *hidden, 1)
        if tasks < 2 or min(widths) < 1:
            raise ValueError("Need multiple tasks and positive layer widths")
        self.tasks = tasks
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for d, k in zip(widths, widths[1:]):
            # Match the independent nn.Linear initialization per task.
            r = d ** -0.5
            self.weights.append(nn.Parameter(torch.empty(tasks, k, d).uniform_(-r, r)))
            self.biases.append(nn.Parameter(torch.empty(tasks, 1, k).uniform_(-r, r)))
        left, right = torch.triu_indices(tasks, tasks, 1)
        eye = torch.eye(tasks)
        self.register_buffer("incidence", eye[left] - eye[right], persistent=False)

    def forward(self, x):
        """[batch, input] or [task, batch, input] -> [batch, task] logits."""
        if x.ndim == 2:
            x = x.expand(self.tasks, -1, -1)
        if x.ndim != 3 or x.size(0) != self.tasks:
            raise ValueError("Expected inputs [B,D] or [T,B,D]")
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if i:
                x = F.leaky_relu(x)
            x = torch.baddbmm(b, x, w.transpose(1, 2))
        return x.squeeze(-1).T

    def penalty(self, reg: Penalty):
        """Unsmoothed GenGL. Norm subgradients at zero are chosen as zero."""
        total = self.weights[0].new_zeros(())
        for layer, w in enumerate(self.weights, 1):
            s = reg.phi ** layer
            if reg.gamma1:
                diff = (self.incidence @ w.flatten(1)).view(-1, *w.shape[1:])
                unit = torch.linalg.vector_norm(diff, dim=2)
                net = torch.linalg.vector_norm(unit, dim=1)
                total = total + (reg.gamma1 / s) * net.sum() + (reg.gamma1 * s) * unit.sum()
            if reg.gamma2:
                group = torch.linalg.vector_norm(w, dim=2)
                total = total + (reg.gamma2 * s) * group.sum() + (reg.gamma2 / s) * w.abs().sum()
        return total


def scores(y, logits):
    """Macro OVR accuracy / AUC, individual AUCs and separate top-1 accuracy."""
    y = np.asarray(y)
    logits = np.asarray(logits)
    if logits.ndim != 2 or y.shape != (len(logits),):
        raise ValueError("Expected y [N] and logits [N, tasks]")
    classes = np.arange(logits.shape[1])
    if not np.array_equal(np.unique(y), classes):
        raise ValueError("Every task must have both positive and negative examples")
    onehot = y[:, None] == classes
    auc = roc_auc_score(onehot, logits, average=None)
    return dict(acc=float(((logits > 0) == onehot).mean()), auc=float(auc.mean()),
                top1=float((logits.argmax(1) == y).mean()), task_auc=auc.tolist())


@torch.no_grad()
def sparse_group_prox_(w, step, l1, group):
    """Prox in a metric with one scalar step per incoming neuron vector."""
    v = w.sign() * (w.abs() - step * l1).clamp_min_(0)
    radius = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    w.copy_(v * (1 - step * group / radius.clamp_min_(torch.finfo(w.dtype).tiny)).clamp_min_(0))


class GroupAdam:
    """For structural diagnostics. Adam moments with a group-shared second moment.

    Backpropagate BCE plus the two task terms only. The two feature terms
    are handled jointly by the exact sparse-group prox after each update.
    """

    def __init__(self, model, reg, lr=1e-3):
        self.model, self.reg, self.lr = model, reg, lr
        self.state = [(torch.zeros_like(w), torch.zeros_like(w[..., :1])) for w in model.weights]
        self.bias_opt = torch.optim.Adam(model.biases, lr=lr)
        self.steps = 0

    @torch.no_grad()
    def step(self):
        self.bias_opt.step()
        self.steps += 1
        for l, (w, (m, v)) in enumerate(zip(self.model.weights, self.state), 1):
            m.lerp_(w.grad, 0.1)
            v.lerp_(w.grad.square().mean(dim=-1, keepdim=True), 0.001)
            step = self.lr / ((v / (1 - 0.999 ** self.steps)).sqrt() + 1e-8)
            w.addcmul_(m, step, value=-1 / (1 - 0.9 ** self.steps))
            if self.reg.gamma2:
                s = self.reg.phi ** l
                sparse_group_prox_(w, step, self.reg.gamma2 / s, self.reg.gamma2 * s)
