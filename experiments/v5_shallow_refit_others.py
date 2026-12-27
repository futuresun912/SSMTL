"""Train-plus-validation sensitivity check for RF1, SARCOS and Isolet."""
import argparse
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from ssmtl import Problem
from .v2_summary import read, save
from .v5_shallow import (SEEDS, calibrated, design, geometry, load_pool, parameters,
                         paths, score, select, split, structural)
from .v5_shallow_refit import merge

NAMES = ('rf1', 'sarcos', 'isolet')


def evaluate(pool, name, seed, config):
    raw = merge(split(pool, name, seed))
    start = perf_counter()
    if config.mapping == 'v4':
        train, test = design(name, raw)
    else:
        train, test = calibrated(*geometry(name, raw), config.level)
    prep = perf_counter()-start
    opts = dict(parameters(name, 'full'), gamma1=config.gamma1, gamma2=config.gamma2,
                max_iter=30000)
    start = perf_counter()
    p = Problem(*train)
    model = p.fit(**opts)
    seconds = perf_counter()-start

    def nrows(part):
        # RF1 and SARCOS share each observation across all output tasks.
        return sum(map(len, part[1])) if name == 'isolet' else len(part[1][0])

    if not model.converged_ or (nrows(train), nrows(test)) != (800, 200):
        raise ValueError('Expected a converged 80/20 fit')
    return dict(dataset=name, seed=seed, variant='full', **vars(config), h=opts['h'],
                mode=opts['mode'], phi=opts['phi'], n_train=nrows(train), n_test=nrows(test),
                **structural(model, p.p), converged=int(model.converged_), residual=model.residual_,
                steps=model.n_iter_, smooth_pairs='', setup_seconds=prep, fit_seconds=seconds,
                **score(model, test))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        rows = []
        for name in NAMES:
            pool = load_pool(args.data_dir, name)
            config = select(name, read(paths(args.out, name)[0]))
            for seed in SEEDS:
                rows.append(evaluate(pool, name, seed, config))
                print(name, seed, flush=True)
    save(args.out/'v5_shallow_refit_others.csv', rows)
