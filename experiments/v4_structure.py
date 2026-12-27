"""Per-minibatch diagonal proximal Adam for COVER. See V4_STRUCTURE.md."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .deep import SETTINGS, preprocess, split_indices
from .v3_structure import ARMS as BASE_ARMS, layer_diagnostics
from ssmtl.deep import SoftSharingMLP, scores
from ssmtl.proximal import ProximalAdam

SEEDS = tuple(range(6101, 6106))
ARMS = dict(BASE_ARMS, demo_origin=BASE_ARMS['full'])


def prepare(x, ix):
    """Fit z-scores only for the ten continuous measurements."""
    arrays = preprocess('cover', x, ix)
    for out, idx in zip(arrays, ix):
        out[:, 10:] = x[idx, 10:]
    return arrays


@torch.no_grad()
def measure(model):
    """Exact zeros and all-neuron Pearson coefficients in the fitted order."""
    result = []
    for i, w in enumerate(list(model.weights)[:-1]):
        layer = layer_diagnostics(w.numpy(), fixed_inputs=(i == 0))
        keys = ('weight_zero', 'neuron_zero', 'net_r', 'unit_r', 'net_count',
                'unit_count', 'net_between', 'net_within', 'relative_net_difference',
                'relative_neuron_difference', 'neuron_norm_sum', 'weight_norm_sum')
        # The fraction of zeros among weights in nonzero incoming vectors.
        live = w.ne(0).any(-1)
        result.append(dict(**{k: layer[k] for k in keys},
                           active_weight_zero=float((w[live] == 0).double().mean())
                           if live.any() else None))
    return result


def fit(train, y, seed, reg, *, epochs=200, origin=1, init='shared', lr=.001, hidden_bias=None):
    """Use the final iterate. No validation, test or structural targets enter fitting."""
    _, tasks, hidden, batch = SETTINGS['cover']
    x = torch.as_tensor(train, dtype=torch.float32)
    labels = F.one_hot(torch.as_tensor(y).long(), tasks).float()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = SoftSharingMLP(x.size(1), tasks, hidden)
        if init == 'shared':
            with torch.no_grad():
                for params in (model.weights, model.biases):
                    for w in list(params)[:-1]:
                        w[1:].copy_(w[:1].clone().expand_as(w[1:]))
        elif init != 'independent':
            raise ValueError('Unknown initialization')
        if hidden_bias is not None:
            with torch.no_grad():
                for bias in list(model.biases)[:-1]:
                    bias.fill_(hidden_bias)
        opt = ProximalAdam(model, reg, lr, origin=origin)
        for _ in range(epochs):
            for i in torch.randperm(len(x)).split(batch):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x[i]), labels[i])
                if reg.gamma1:
                    loss = loss + opt.task_penalty()
                loss.backward()
                opt.step()
        return model.eval()


def run(data_dir, out, seeds=SEEDS):
    with np.load(data_dir/'cover.npz') as f:
        x, y = f['X'], f['y']
    out.mkdir(parents=True, exist_ok=True)
    with (out/'v4_structure.jsonl').open('w') as records:
        for seed in seeds:
            ix = split_indices(y, SETTINGS['cover'][0], seed)
            tr, val, test = prepare(x, ix)
            for name, reg in ARMS.items():
                start = perf_counter()
                origin = int(name != 'demo_origin')
                model = fit(tr, y[ix[0]], seed, reg, origin=origin)
                seconds = perf_counter()-start
                with torch.no_grad():
                    v = scores(y[ix[1]], model(torch.as_tensor(val)).numpy())
                    t = scores(y[ix[2]], model(torch.as_tensor(test)).numpy())
                row = dict(seed=seed, variant=name, origin=origin, init='shared', epochs=200,
                           lr=.001, hidden_bias=None, seconds=seconds, layers=measure(model), **vars(reg),
                           val_acc=v['acc'], val_auc=v['auc'], **t)
                print(json.dumps(row, allow_nan=False), file=records, flush=True)
                print(seed, name, round(seconds, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir, args.out, args.seeds)
