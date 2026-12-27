"""Separate COVER learning curve. Keep validation and test indices fixed."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from .v4_cover import SEEDS, ARMS, fit, scores, normalized, diagnostics, split_indices, transform


def nested(y, seed):
    train, val, test = split_indices(y, 2000, seed)
    eligible = np.setdiff1d(np.arange(len(y)), np.concatenate((train, val, test)))
    extra = np.random.default_rng(seed).choice(eligible, 2400, replace=False)
    return np.concatenate((train, extra)), val, test


def run(x, y, seed, n):
    train, va, te = nested(y, seed)
    if n not in (2400, 3600):
        raise ValueError('Use 2400 or 3600 for the extra-label diagnostic')
    tr = train[:n]
    start = perf_counter()
    (train, val, test), _ = transform([x[tr], x[va], x[te]], y[tr])
    prep = perf_counter()-start
    reg = ARMS['full']
    start = perf_counter()
    model, weight, log = fit(train, y[tr], val, y[va], seed, reg)
    seconds = perf_counter()-start
    with torch.no_grad():
        z = model(torch.as_tensor(test))
        met = scores(y[te], normalized(z, weight).numpy())
        layers = [diagnostics(w.double().numpy()) for w in list(model.weights)[:-1]]
    return dict(seed=seed, dataset='cover', n_train=n, n_val=len(va), n_test=len(te),
                counts=np.bincount(y[tr]).tolist(), **vars(reg), **met, layers=layers,
                raw_auc=scores(y[te], z.numpy())['auc'], feature_seconds=prep,
                train_seconds=seconds, **log)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    p.add_argument('--sizes', type=int, nargs='+', default=(2400, 3600))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with np.load(args.data_dir/'cover.npz') as source:
        x, y = source['X'], source['y']
    for size in args.sizes:
        with (args.out/f'v4_budget_{size}.jsonl').open('w') as f:
            for seed in SEEDS:
                record = run(x, y, seed, size)
                print(json.dumps(record, allow_nan=False), file=f, flush=True)
                print(seed, size, round(record['feature_seconds'], 2),
                      round(record['train_seconds'], 2), flush=True)
