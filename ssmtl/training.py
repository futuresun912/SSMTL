"""Train SSMTLt with Adam and the four Table 1 penalties."""
from __future__ import annotations

import copy
from math import isfinite
from numbers import Integral
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

from .deep import SoftSharingMLP
from .gengl_torch import deep_penalty


def _targets(y):
    """Convert consecutive class IDs or independent binary tasks to [N,T]."""
    y = torch.as_tensor(y).detach().cpu()
    if y.numel() == 0 or y.is_complex():
        raise ValueError("Expected nonempty real-valued labels")
    if y.ndim == 1:
        classes = y.unique(sorted=True)
        if not torch.equal(classes, torch.arange(len(classes))):
            raise ValueError("Expected consecutive class labels starting at 0")
        y = F.one_hot(y.long(), num_classes=len(classes))
    if y.ndim != 2 or min(y.shape) < 2 or not ((y == 0) | (y == 1)).all():
        raise ValueError("Expected labels [N] or a binary target matrix [N,T] for T >= 2")
    if not ((y == 0).any(dim=0) & (y == 1).any(dim=0)).all():
        raise ValueError("Every task needs both positive and negative samples")
    return y.float()


def _features(x, labels, device):
    x = torch.as_tensor(x, dtype=torch.float32, device=device).detach()
    if (x.ndim not in (2, 3) or x.shape[-2] != len(labels) or x.shape[-1] < 1 or
            (x.ndim == 3 and x.shape[0] != labels.shape[1]) or not x.isfinite().all()):
        raise ValueError("Expected finite features [N,D] or [T,N,D] matching the labels")
    return x


def fit_ssmtlt(train_x, train_y, val_x, val_y, *, hidden=(50, 50, 25), batch_size=128,
               gamma1=1e-6, gamma2=1e-6, phi=2., origin=1, mode='full', mu=None,
               seed=2023, lr=.001, epochs=200, patience=40, validate_every=5, device='cpu',
               analytic=False):
    """Return the validation-selected SoftSharingMLP and a training log.

    Features can be shared [N,D] or task-specific [T,N,D]. Use class indices
    [N] starting at zero for one-vs-rest, or binary targets [N,T]. Every task
    must contain both outcomes in each partition. Fit preprocessing on training
    features before calling this function. The returned model predicts raw
    logits [N,T]. No projection, calibration or augmentation is applied.

    Use mean binary cross entropy plus deep_penalty on weights, excluding biases.
    The first checkpoint maximizing macro validation ACC + AUC wins. Both
    patience and validate_every count epochs. The training log contains the
    validation history, selected epoch and elapsed training time in seconds.
    """
    start = perf_counter()
    hidden = tuple(hidden)
    for value in (epochs, patience, validate_every, batch_size, *hidden):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError("Epoch, batch and layer sizes must be positive integers")
    if not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    if not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("seed must be a nonnegative 64-bit integer")
    target, validation = _targets(train_y), _targets(val_y)
    train = _features(train_x, target, device)
    val = _features(val_x, validation, device)
    if target.shape[1] != validation.shape[1] or train.shape[-1] != val.shape[-1]:
        raise ValueError("Training and validation task counts and feature widths must agree")
    target = target.to(device)
    validation = validation.numpy()
    # Isolate initialization and shuffling from the caller's RNG streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        model = SoftSharingMLP(train.shape[-1], target.shape[1], hidden).float().to(device)
        rng = torch.Generator()
        rng.set_state(torch.get_rng_state())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(target), generator=rng).to(device)
        for idx in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train.index_select(-2, idx))
            loss = F.binary_cross_entropy_with_logits(logits, target[idx])
            regularizer = deep_penalty(model.weights, gamma1, gamma2, phi,
                                       origin=origin, mode=mode, mu=mu, analytic=analytic)
            (loss + regularizer).backward()
            optimizer.step()
        if epoch % validate_every and epoch != epochs:
            continue
        with torch.no_grad():
            z = model(val).cpu().numpy()
        if not np.isfinite(z).all():
            raise FloatingPointError(f"Non-finite validation logits at epoch {epoch}")
        acc = float(((z > 0) == validation).mean())
        auc = float(roc_auc_score(validation, z, average="macro"))
        history.append(dict(epoch=epoch, acc=acc, auc=auc))
        if best is None or acc + auc > best['acc'] + best['auc']:
            best = history[-1]
            state = copy.deepcopy(model.state_dict())
        elif epoch - best['epoch'] >= patience:
            break
    model.load_state_dict(state)
    return model.eval(), dict(best_epoch=best['epoch'], epochs=epoch, val_acc=best['acc'],
                              val_auc=best['auc'], history=history, seconds=perf_counter()-start)
