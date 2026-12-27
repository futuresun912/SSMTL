"""Fresh Table A3 fits and a separate COVER terrain feature control. See V3_DEEP.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ssmtl.deep import scores
from ssmtl.training import fit_ssmtlt
from .deep import SETTINGS, preprocess, split_indices
from .deep_structure import diagnostics

CONFIG = dict(gamma1=1e-6, gamma2=1e-6, phi=2., lr=.001, origin=1, mode='full',
              mu=None, validate_every=5, patience=40)


def run(name, args):
    size, tasks, hidden, batch = SETTINGS[name]
    with np.load(args.data_dir / f'{name}.npz') as data:
        x, y = data['X'], data['y']
    suffix = '_terrain' if args.terrain else ''
    with (args.out / f'v3_deep_{name}{suffix}.jsonl').open('w') as fp:
        for seed in range(args.seed, args.seed+args.repeats):
            splits = split_indices(y, size, seed)
            tr, va, te = (y[s] for s in splits)
            if args.terrain:
                from .v2_cover import transform
                train, val, test = transform([x[s] for s in splits], tr)
            else:
                train, val, test = preprocess(name, x, splits)
            model, log = fit_ssmtlt(train, tr, val, va, seed=seed, hidden=hidden,
                                    batch_size=batch, epochs=args.epochs,
                                    device=args.device, **CONFIG)
            if model.tasks != tasks:
                raise ValueError("Incorrect task count for Table A3")
            with torch.no_grad():
                z = model(torch.as_tensor(test, device=args.device)).cpu().numpy()
                layers = [diagnostics(w.double().cpu().numpy())
                          for w in list(model.weights)[:-1]]
            row = dict(dataset=name, seed=seed, n_train=len(tr), n_val=len(va), n_test=len(te),
                       input_dim=train.shape[1], tasks=tasks, hidden=hidden, batch_size=batch,
                       epoch_cap=args.epochs, device=args.device, layers=layers,
                       **CONFIG, **log, **scores(te, z))
            if args.terrain:
                row['representation'] = 'terrain'
            print(json.dumps(row, allow_nan=False), file=fp, flush=True)
            print(name, seed, log['best_epoch'], log['epochs'], log['seconds'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    p.add_argument('--seed', type=int, default=4101)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--dataset', nargs='+', choices=SETTINGS, default=list(SETTINGS))
    p.add_argument('--device', default='cpu')
    p.add_argument('--terrain', action='store_true',
                   help='Use only with --dataset cover for a separate train-only feature study')
    args = p.parse_args()
    if args.repeats < 1 or args.epochs < 1 or args.seed < 0 or args.seed+args.repeats+1 >= 2**32:
        p.error("Check epochs, repeats and the 32-bit split seed range")
    if args.terrain and args.dataset != ['cover']:
        p.error("--terrain requires --dataset cover")
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.dataset:
        run(name, args)


if __name__ == '__main__':
    main()
