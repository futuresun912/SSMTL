"""Secondary Parkinsons fit using training and validation after freezing the map.

This sensitivity experiment was added after the primary evaluation. The test
indices remain unchanged and no test or validation measurement selects a fit.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ssmtl import Problem
from .v2_summary import read, save
from .v5_shallow import (SEEDS, candidates, load_pool, parameters, paths, previous_voice,
                         reliability, score, select, solve, split, structural, voice)
from .v5_shallow_stability import EXTRA, aggregate


def merge(raw):
    """Join the original training and validation rows within each patient."""
    train, val, test = raw
    joined = tuple([np.concatenate((x, y), axis=0) for x, y in zip(a, b)]
                   for a, b in zip(train, val))
    return joined, test


def arms(folder):
    name = 'parkinsons'
    return {'full': select(name, read(paths(folder, name)[0])), 'v4': next(candidates(name))}


def evaluate(pool, seed, frozen):
    name = 'parkinsons'
    raw = merge(split(pool, name, seed))
    for variant, config in frozen.items():
        start = perf_counter()
        if config.mapping == 'v4':
            train, test = previous_voice(raw)
        else:
            train, test = reliability(*voice(raw), config.level)
        prep = perf_counter()-start
        opts = dict(parameters(name, 'full'), gamma1=config.gamma1, gamma2=config.gamma2)
        start = perf_counter()
        p = Problem(*train)
        model, log = solve(name, p, opts)
        seconds = perf_counter()-start
        yield dict(dataset=name, seed=seed, variant=variant, **vars(config), h=opts['h'],
                   mode=opts['mode'], phi=opts['phi'], n_train=sum(map(len, train[1])),
                   n_test=sum(map(len, test[1])), **structural(model, p.p),
                   converged=int(model.converged_), residual=model.residual_, steps=model.n_iter_,
                   smooth_pairs=log.smooth_pairs, setup_seconds=prep, fit_seconds=seconds,
                   **score(model, test))


def summarize(folder):
    rows = read(folder/'v5_shallow_refit.csv')
    if (len(rows) != 2*(len(SEEDS)+len(EXTRA))
            or any(int(r['n_train'])+int(r['n_test']) != 5875 for r in rows)):
        raise ValueError('Incomplete refit experiments')
    return aggregate([r for r in rows if int(r['seed']) in SEEDS],
                     [r for r in rows if int(r['seed']) in EXTRA], arms(folder))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    args = p.parse_args()
    frozen = arms(args.out)
    with threadpool_limits(limits=1):
        pool = load_pool(args.data_dir, 'parkinsons')
        rows = []
        for seed in SEEDS+EXTRA:
            rows.extend(evaluate(pool, seed, frozen))
            print(seed, flush=True)
    save(args.out/'v5_shallow_refit.csv', rows)
    save(args.out/'v5_shallow_refit_summary.csv', summarize(args.out))
