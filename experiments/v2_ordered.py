"""Impose depth-ordered sparsity after fitting COVER. See V2_COVER.md."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ssmtl.deep import scores
from .v2_cover import SEEDS, indices, transform, fit, layer_stats, calibrate
from .v2_deep_compact import compact_info
from .v2_sampling import uniform_indices

STRENGTHS = (.0, .25, .5, .75, 1., 1.25, 1.5)
TOLERANCE = .002
DESIGNS = ('paired', 'uniform', 'extra')


def ordered(layers):
    return all(a['neuron_zero'] < b['neuron_zero'] and a['weight_zero'] > b['weight_zero']
               for a, b in zip(layers, layers[1:]))


@torch.no_grad()
def targets(model, train):
    """Cache the original preactivation targets, without any validation samples."""
    x = torch.as_tensor(train).expand(model.tasks, -1, -1)
    result = []
    for w, b in zip(model.weights, model.biases):
        z = torch.baddbmm(b, x, w.transpose(1, 2))
        result.append((x, z))
        x = F.leaky_relu(z)
    return result


def prune(mask, score, count):
    """Remove the least salient eligible locations up to a global count."""
    if count > 0:
        idx = score.masked_fill(~mask, torch.inf).flatten().argsort(stable=True)
        mask.flatten()[idx[:count]] = False


def masks(model, data, strength, scaled=True):
    """Adaptive minimum row fractions forward, minimum entry fractions backward."""
    result = []
    prev = None
    last_fraction = -.01
    for i, rate in enumerate((.05, .2, .32)):
        w = model.weights[i]
        active = w != 0
        if prev is not None:
            active &= prev[:, None, :]
        live = active.any(2)
        # Rank by variation of the downstream signal lost by removing this unit.
        saliency = F.leaky_relu(data[i][1]).std(1) * model.weights[i+1].norm(dim=1)
        minimum = max(rate*strength, last_fraction+.01)
        count = int(np.ceil(minimum*live.numel())) - int((~live).sum())
        prune(live, saliency, count)
        active &= live[..., None]
        result.append(active)
        last_fraction = float((~live).double().mean())
        prev = live

    last_fraction = -.02
    for i in (2, 1, 0):
        mask = result[i]
        minimum = max((.42, .36, .30)[i]*strength, last_fraction+.02)
        count = int(np.ceil(minimum*mask.numel())) - int((~mask).sum())
        if count > 0:
            w = model.weights[i]
            saliency = w.abs()
            if scaled:
                saliency = saliency * data[i][0].std(dim=1, keepdim=True)
            # Reserve one live connection for every retained neuron.
            eligible = mask.clone()
            keep = saliency.masked_fill(~mask, -1).argmax(2, keepdim=True)
            eligible.scatter_(2, keep, False)
            prune(eligible, saliency, count)
            mask &= eligible.scatter_(2, keep, True)
        last_fraction = float((~mask).double().mean())
    return result


@torch.no_grad()
def reconstruct(model, data, support, coefficient=.001):
    """Layerwise ridge reconstruction on fixed masks with free biases."""
    result = copy.deepcopy(model)
    x = data[0][0].double()
    for i, (w, b) in enumerate(zip(result.weights, result.biases)):
        target = data[i][1].double()
        xm, ym = x.mean(1, keepdim=True), target.mean(1, keepdim=True)
        inputs = x - xm
        gram = inputs.transpose(1, 2) @ inputs
        rhs = (target - ym).transpose(1, 2) @ inputs
        live = support[i] if i < len(support) else support[-1].any(2)[:, None, :]
        # Minimize mean squared preactivation error + coefficient ||W - W_fit||².
        ridge = coefficient*len(x[0])
        a = gram[:, None, :, :] * live[..., None] * live[..., None, :]
        a.diagonal(dim1=-2, dim2=-1).add_(ridge)
        rhs = (rhs+ridge*w.double()) * live
        solution = torch.linalg.solve(a, rhs.unsqueeze(-1)).squeeze(-1)
        w.copy_(solution)
        b.copy_((ym - xm @ solution.transpose(1, 2)) * live.any(2)[:, None, :])
        x = F.leaky_relu(torch.baddbmm(b.double(), x, w.double().transpose(1, 2)))
    return result


@torch.no_grad()
def select(model, weight, prior, train, val, y):
    x = torch.as_tensor(val)
    def evaluate(m):
        return scores(y, calibrate(m(x), weight, prior).numpy())
    base = evaluate(model)
    data = targets(model, train)
    # Fall back to raw entry magnitudes only if no scaled mask passes.
    for scaled in (True, False):
        for t in reversed(STRENGTHS):
            support = masks(model, data, t, scaled=scaled)
            candidate = reconstruct(model, data, support)
            result = evaluate(candidate)
            if (all(result[k] >= base[k]-TOLERANCE for k in ('auc', 'acc'))
                    and ordered(layer_stats(candidate))):
                return candidate, t, scaled, result
    return model, None, None, base


@torch.no_grad()
def report(seed, design, train, val, test, yv, yt, model, weight, prior, log):
    chosen, strength, scaled, validation = select(model, weight, prior, train, val, yv)
    layers = layer_stats(chosen)
    compression = compact_info(chosen, torch.as_tensor(train[:64]))
    x = torch.as_tensor(test)
    estimate = scores(yt, calibrate(chosen(x), weight, prior).numpy())
    base = scores(yt, calibrate(model(x), weight, prior).numpy())
    return dict(dataset='cover', design=design, series='previous' if seed < 3000 else 'fresh',
                seed=seed, n_train=len(train), n_val=len(val), n_test=len(test), **log,
                strength=strength, scaled=scaled, ordered=ordered(layers), **estimate, **compression,
                sparse_val_acc=validation['acc'], sparse_val_auc=validation['auc'],
                preprojection_acc=base['acc'], preprojection_auc=base['auc'],
                layers=layers, before_layers=layer_stats(model))


def run(x, y, design, seed):
    tr, va, te = uniform_indices(y, seed) if design == 'uniform' else indices(y, seed, design)
    train, val, test = transform([x[i] for i in (tr, va, te)], y[tr])
    fitted = fit(train, val, y[tr], y[va], seed, batch=512 if design == 'extra' else 128)
    return report(seed, design, train, val, test, y[va], y[te], *fitted)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with np.load(args.data_dir / 'cover.npz') as data:
        x, y = data['X'], data['y']
    with (args.out / 'v2_ordered.jsonl').open('w') as fp:
        for design in DESIGNS:
            for seed in SEEDS:
                row = run(x, y, design, seed)
                print(json.dumps(row, allow_nan=False), file=fp, flush=True)


if __name__ == '__main__':
    main()
