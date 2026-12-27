"""Frozen regularization paths with no support projection or refitting."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from ssmtl import Problem
from ssmtl.hybrid import fit_hybrid
from .v2_shallow import design, parameters, structural, MODES
from .shallow import split, load_pool, score
from .v2_voice import voice as acoustic_map
from scipy.spatial.distance import cdist

SEEDS = tuple(range(6101, 6111))


def voice(parts, rank=128, kind='smooth'):
    """Reuse the train-only V2 landmarks, with an alternative kernel."""
    def smooth(x, y):
        return .4*(x @ y.T) + .6*np.exp(-cdist(x, y, 'sqeuclidean'))
    if kind == 'original':
        return acoustic_map(parts, rank)
    if kind == 'smooth':
        return acoustic_map(parts, rank, kernel_fn=smooth)
    raise ValueError('Unknown kernel')


def solve(name, problem, params):
    if name == 'parkinsons':
        opts = {k: params[k] for k in ('gamma1', 'gamma2', 'phi', 'h', 'mode')}
        return fit_hybrid(problem, **opts, radius=.06, tol=1e-6, max_iter=5000)
    return problem.fit(**params), None


def candidates(name):
    if name == 'parkinsons':
        for kind in ('smooth', 'original'):
            for a, b in ((6e-5,.0025), (8e-5,.002), (1e-4,.0035), (6e-5,.004),
                         (7e-5,.006), (5e-5,.008)):
                yield kind, a, b
    else:
        conf = parameters(name, 'full')
        for f in (1, 2, 4, 8):
            yield 'standard', conf['gamma1'], f*conf['gamma2']


def settings(name, compact=False):
    if name == 'parkinsons':
        return ('smooth', 5e-5, .008) if compact else ('smooth', 6e-5, .004)
    return list(candidates(name))[-1 if compact else 0]


def records(name, pool, seed, development=False):
    raw = split(pool, name, seed)
    if development:
        raw = raw[:2]
        configs = [('full', p) for p in candidates(name)]
    else:
        configs = [(variant, settings(name)) for variant in MODES]
        configs.append(('compact', settings(name, True)))
    cache = {}
    for variant, (kind, a, b) in configs:
        if kind not in cache:
            parts = voice(raw, kind=kind) if name == 'parkinsons' else design(name, raw)
            cache[kind] = (Problem(*parts[0]), parts)
        problem, parts = cache[kind]
        opts = parameters(name, 'full' if variant == 'compact' else variant)
        opts.update(gamma1=a, gamma2=b)
        if name == "sarcos" and variant == "task":
            opts.update(max_iter=30000)
        start = perf_counter()
        model, log = solve(name, problem, opts)
        elapsed = perf_counter()-start
        row = dict(dataset=name, seed=seed, variant=variant, features_map=kind,
                   solver='hybrid' if log else 'admm', gamma1=a, gamma2=b, phi=opts['phi'],
                   h=opts['h'], mode=opts['mode'], val_nmse=score(model, parts[1])['nmse'],
                   **structural(model, problem.p), steps=model.n_iter_, residual=model.residual_,
                   converged=int(model.converged_), smooth_pairs=log.smooth_pairs if log else '',
                   seconds=elapsed)
        if not development:
            row.update(score(model, parts[2]))
        yield row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', nargs='+', default=['rf1','sarcos','isolet','parkinsons'],
                   choices=('rf1','sarcos','isolet','parkinsons'))
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    p.add_argument('--dev', action='store_true')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for name in args.dataset:
            pool = load_pool(args.data_dir, name)
            suffix = '_dev' if args.dev else ''
            with (args.out/f'v4_shallow_{name}{suffix}.csv').open('w', newline='') as f:
                writer = None
                for seed in (range(7501, 7507) if args.dev else SEEDS):
                    for row in records(name, pool, seed, args.dev):
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                    print(name, seed, flush=True)
