"""Joint sparsity and sharing measurements across all hidden neurons on COVER."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ssmtl.deep import SoftSharingMLP, scores
from ssmtl.depth import DepthAdam, LayerPenalty
from .deep import split_indices, SETTINGS
from .v4_structure import measure, prepare

SEEDS = tuple(range(8101, 8106))
DEV = tuple(range(8201, 8207))
REPLICATION = tuple(range(8601, 8621))
SENSITIVITY = tuple(range(8301, 8321))
EPOCHS, BATCH = 40, 256
RATES = (.0036, .006, .006, .006)
HIDDEN_BIASES = (.1, .05, 0.)
GAIN_SD = .8


def schedule():
    """Per-layer choices, in units of 1e-6. See V5_STRUCTURE.md."""
    full, table = [], []
    for level, (task, row, entry, direction) in enumerate((
            (1, 10, 40, 1000), (3, 20, 10, 150), (4.5, 120, 1.25, 0), (1, 160, .625, 0)), 1):
        s = 2**level
        full.append(LayerPenalty(task*1e-6/s, task*1e-6*s, row*1e-6, entry*1e-6, direction*1e-6))
        table.append(LayerPenalty(1e-6/s, 1e-6*s, 1e-5*s, 1e-5/s))
    return dict(full=full, calibrated=[replace(p, direction=0.) for p in full],
                table=table, feature=[replace(p, network=0., neuron=0., direction=0.) for p in full],
                task=[replace(p, row=0., entry=0.) for p in full])


ARMS = schedule()


@torch.no_grad()
def initialize():
    """Use common random filter directions with exchangeable task-specific gains."""
    _, tasks, hidden, _ = SETTINGS['cover']
    model = SoftSharingMLP(54, tasks, hidden)
    for layer, b in enumerate(HIDDEN_BIASES):
        w = model.weights[layer]
        w[1:].copy_(w[:1].clone().expand_as(w[1:]))
        model.biases[layer].fill_(b)
        g = (torch.randn(*w.shape[:2], 1)*GAIN_SD).exp().clip(.05, 5.)
        w.mul_(g / g.square().mean().sqrt())
    return model


def fit(train, y, seed, penalties, epochs=EPOCHS):
    """Use training data only. Measure initialization for a reference."""
    x = torch.as_tensor(train, dtype=torch.float32)
    labels = F.one_hot(torch.as_tensor(y).long(), 7).float()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = initialize()
        initial = measure(model)
        opt = DepthAdam(model, penalties, RATES)
        for epoch in range(1, epochs+1):
            if epoch == 32:
                for group in opt.param_groups:
                    group['lr'] *= .5
            for idx in torch.randperm(len(x)).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x[idx]), labels[idx])
                loss.backward()
                opt.step()
        return model.eval(), initial


def run(data_dir, out, seeds=SEEDS, *, suffix=''):
    development = suffix == '_dev'
    with np.load(data_dir/'cover.npz') as f:
        x, y = f['X'], f['y']
    out.mkdir(parents=True, exist_ok=True)
    file = 'v5_structure' + suffix + '.jsonl'
    with (out/file).open('w') as records:
        for seed in seeds:
            ix = split_indices(y, SETTINGS['cover'][0], seed)
            train, val, test = prepare(x, ix)
            for name, penalties in ARMS.items():
                if suffix and name != 'full':
                    continue
                start = perf_counter()
                model, initial = fit(train, y[ix[0]], seed, penalties)
                elapsed = perf_counter()-start
                row = dict(seed=seed, variant=name, initial=initial, layers=measure(model),
                           penalties=[asdict(p) for p in penalties], epochs=EPOCHS,
                           rates=RATES, batch=BATCH, biases=HIDDEN_BIASES, gain_sd=GAIN_SD,
                           seconds=elapsed)
                with torch.no_grad():
                    row['train_auc'] = scores(y[ix[0]], model(torch.as_tensor(train)).numpy())['auc']
                    if not development:
                        v = scores(y[ix[1]], model(torch.as_tensor(val)).numpy())
                        t = scores(y[ix[2]], model(torch.as_tensor(test)).numpy())
                        row.update(val_acc=v['acc'], val_auc=v['auc'], **t)
                print(json.dumps(row, allow_nan=False), file=records, flush=True)
                print(seed, name, round(elapsed, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    p.add_argument('--seeds', type=int, nargs='+')
    mode = p.add_mutually_exclusive_group()
    modes = dict(dev=DEV, replication=REPLICATION, sensitivity=SENSITIVITY)
    for key in modes:
        mode.add_argument('--' + key, action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    key = next((k for k in modes if getattr(args, k)), '')
    run(args.data_dir, args.out, args.seeds or modes.get(key, SEEDS),
        suffix='_' + key if key else '')
