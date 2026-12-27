"""Direct proximal SSMTLt for MNIST and SSD, with same-view matched controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from ssmtl.deep import SoftSharingMLP, GroupAdam, Penalty, scores
from ssmtl.gengl_torch import deep_penalty, add_task_grad_
from .deep import SETTINGS, split_indices, preprocess
from .deep_extended import mnist_views
from .v2_deep import mnist_eval_views, structure

SEEDS = tuple(range(6101, 6111))


@torch.no_grad()
def predict(model, x):
    """Average logits over a centered image and a symmetric translation orbit."""
    if x.ndim == 2:
        return model(x)
    raw = model(x.flatten(0, 1)).view(len(x), x.shape[1], -1)
    return .5 * (raw[0] + raw[1:].mean(0))


def conditional(logits):
    """Log ratio of the posterior probability to 1/2 conditional on exactly one positive label."""
    return logits.log_softmax(1) + np.log(2.)


def fit(name, x, y, val, vy, seed, reg, augment=None, epochs=160, lr=.003, direct=False):
    """BCE and both task terms by gradient, both selection terms by joint prox."""
    if (val is None) != (vy is None) or epochs < 1:
        raise ValueError('Supply both validation arrays or neither, and positive epochs')
    _, tasks, hidden, batch = SETTINGS[name]
    start = perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = SoftSharingMLP(x.shape[1], tasks, hidden)
        opt = GroupAdam(net, reg, lr)
        target = F.one_hot(torch.as_tensor(y).long(), tasks).float()
        history = []
        best = None
        for epoch in range(1, epochs+1):
            view = x if augment is None else augment()
            for idx in torch.randperm(len(y)).split(batch):
                net.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(net(view[idx]), target[idx])
                if reg.gamma1 and not direct:
                    loss = loss + deep_penalty(net.weights, reg.gamma1, 0., reg.phi,
                                               mode='task', analytic=True)
                loss.backward()
                if direct and reg.gamma1:
                    add_task_grad_(net.weights, reg.gamma1, reg.phi)
                opt.step()
            if val is None or (epoch % 5 and epoch != epochs):
                continue
            check = scores(vy, conditional(predict(net, val)).numpy())
            value = check['acc']+check['auc']
            history.append(dict(epoch=epoch, val_acc=check['acc'], val_auc=check['auc']))
            if best is None or value > best:
                best, state, winner = value, deepcopy(net.state_dict()), history[-1]
            elif epoch - winner['epoch'] >= 35:
                break
    if val is None:
        return net.eval(), dict(epoch=epochs, lr=lr, **vars(reg), seconds=perf_counter()-start)
    net.load_state_dict(state)
    return net.eval(), dict(**winner, history=history, ran=epoch, lr=lr, **vars(reg),
                            seconds=perf_counter()-start)


def prepare(name, x, y, seed):
    ix = split_indices(y, SETTINGS[name][0], seed)
    if name == 'mnist':
        images = [x[s] for s in ix]
        (train, _, _), augment, basis = mnist_views(images, 'cpu', return_basis=True)
        val, test = mnist_eval_views(*images, basis=basis)
    else:
        train, val, test = preprocess(name, x, ix)
        augment = None
    return tuple(map(torch.as_tensor, (train, val, test))), [y[s] for s in ix], augment


def run(name, x, y, seed, reg, *, evaluate=True, **options):
    (train, val, test), (ty, vy, sy), augment = prepare(name, x, y, seed)
    model, log = fit(name, train, ty, val, vy, seed, reg, augment, **options)
    row = dict(dataset=name, seed=seed, **log, **structure(model))
    if evaluate:
        raw = predict(model, test)
        row.update(scores(sy, conditional(raw).numpy()), raw=scores(sy, raw.numpy()))
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--dataset', nargs='+', choices=('ssd','mnist'), default=['ssd','mnist'])
    p.add_argument('--control', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.dataset:
        with np.load(args.data_dir/f'{name}.npz') as pool:
            x, y = pool['X'], pool['y']
        penalty = Penalty(0., 0.) if args.control else Penalty(1e-6, 1e-5)
        suffix = '_control' if args.control else ''
        with (args.out/f'v4_deep_{name}{suffix}.jsonl').open('w') as f:
            for seed in args.seeds:
                r = run(name, x, y, seed, penalty)
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
                print(name, seed, r['epoch'], round(r['seconds'], 1), flush=True)
