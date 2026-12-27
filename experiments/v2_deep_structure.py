"""Matched COVER ablations with a diagonal-metric sparse-group proximal step."""
from pathlib import Path
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .deep import SETTINGS, preprocess, split_indices
from .deep_structure import diagnostics
from ssmtl.deep import SoftSharingMLP, Penalty, scores


@torch.no_grad()
def diagonal_group_prox(x, metric, l1, group, steps=28):
    """Minimize .5||u-x||_H^2 + l1||u||_1 + group||u||_2 per incoming vector.

    H is diagonal and positive. If ||soft(Hx, l1)||_2 <= group, the solution
    is zero. Otherwise its radius r solves ||soft(Hx,l1)/(Hr + group)||=1.
    """
    z = x * metric
    a = z.sign() * (z.abs() - l1).clamp_min_(0.)
    upper = (a / metric).norm(dim=-1, keepdim=True)
    if group == 0:
        return a / metric
    active = a.norm(dim=-1, keepdim=True) > group
    lower = torch.zeros_like(upper)
    for _ in range(steps):
        mid = .5 * (lower + upper)
        increase = (a / (metric * mid + group)).norm(dim=-1, keepdim=True) > 1
        lower = torch.where(increase, mid, lower)
        upper = torch.where(increase, upper, mid)
    r = torch.where(active, .5 * (lower + upper), 0.)
    return a * r / (r * metric + group)


@torch.no_grad()
def epoch_prox(model, opt, reg, batches, origin=1, drop=None):
    """Apply feature penalties once per epoch in the final Adam metric."""
    if not reg.gamma2:
        return
    params = opt.param_groups[0]
    for layer, w in enumerate(model.weights, origin):
        state = opt.state[w]
        variance = state['exp_avg_sq'] / (1-params['betas'][1]**state['step'].item())
        metric = (variance.sqrt() + params['eps']) / (batches * params['lr'])
        s = reg.phi**layer
        l1 = 0. if drop == 'weight' else reg.gamma2/s
        group = 0. if drop == 'neuron' else reg.gamma2*s
        w.copy_(diagonal_group_prox(w, metric, l1, group))


def fit_structure(train, target, reg, seed, epochs=200, shared=False, device='cpu', origin=1,
                  drop=None):
    if drop not in (None, 'net_diff', 'neuron_diff', 'neuron', 'weight'):
        raise ValueError('Unknown Table 1 term')
    torch.manual_seed(seed)
    _, tasks, hidden, batch = SETTINGS['cover']
    model = SoftSharingMLP(train.shape[1], tasks, hidden).to(device)
    if shared:
        with torch.no_grad():
            for w, b in zip(list(model.weights)[:-1], list(model.biases)[:-1]):
                w[1:].copy_(w[:1].expand_as(w[1:]))
                b[1:].copy_(b[:1].expand_as(b[1:]))
    x = torch.as_tensor(train, device=device)
    y = F.one_hot(torch.as_tensor(target, device=device).long(), tasks).float()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    task = Penalty(reg.gamma1, 0., reg.phi)
    for _ in range(epochs):
        batches = torch.randperm(len(x), device=device).split(batch)
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            (loss + task_penalty(model, task, origin, drop)).backward()
            opt.step()
        epoch_prox(model, opt, reg, len(batches), origin, drop)
    return model


def task_penalty(model, task, origin, drop=None):
    if (origin == 1 and drop not in ('net_diff', 'neuron_diff')) or not task.gamma1:
        return model.penalty(task)
    value = model.weights[0].new_zeros(())
    for l, w in enumerate(model.weights, origin):
        d = (model.incidence @ w.flatten(1)).view(-1, *w.shape[1:])
        unit = d.norm(dim=2)
        s = task.phi**l
        if drop == 'net_diff':
            value = value + (task.gamma1*s) * unit.sum()
        elif drop == 'neuron_diff':
            value = value + (task.gamma1/s) * unit.norm(dim=1).sum()
        else:
            value = value + task.gamma1 * (unit.norm(dim=1).sum()/s + unit.sum()*s)
    return value


def run(data_dir, out, origins=(1, 0), seeds=range(3101, 3106), device='cpu'):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data_dir / 'cover.npz') as f:
        x, y = f['X'], f['y']
    configs = [('full', Penalty(1e-6, 1e-5)), ('feature', Penalty(0., 1e-5)),
               ('task', Penalty(1e-6, 0.))]
    for origin in origins:
        with (out / f'v2_deep_structure_{origin}.jsonl').open('w') as f:
            for seed in seeds:
                ix = split_indices(y, 2000, seed)
                train, val, test = preprocess('cover', x, ix)
                for tag, reg in configs:
                    start = perf_counter()
                    model = fit_structure(train, y[ix[0]], reg, seed, shared=True,
                                          origin=origin, device=device)
                    elapsed = perf_counter()-start
                    with torch.no_grad():
                        layers = [diagnostics(w.cpu().double().numpy())
                                  for w in list(model.weights)[:-1]]
                        validation = scores(y[ix[1]], model(torch.as_tensor(
                            val, device=device)).cpu().numpy())
                        result = scores(y[ix[2]], model(torch.as_tensor(
                            test, device=device)).cpu().numpy())
                    row = dict(dataset='cover', seed=seed, variant=tag, origin=origin, shared=True,
                               epochs=200, **vars(reg), layers=layers, seconds=elapsed,
                               val_acc=validation['acc'], val_auc=validation['auc'], **result)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(origin, seed, tag, round(elapsed, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    p.add_argument('--origins', nargs='+', type=int, choices=(0, 1), default=[1, 0])
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir, args.out, args.origins, device=args.device)
