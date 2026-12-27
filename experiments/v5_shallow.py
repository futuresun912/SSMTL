"""V5 matrix experiments. Select a sparse preset on development draws only."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve as linear_solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from ssmtl import Problem
from .shallow import split, load_pool, score, standardize
from .v2_shallow import design, dynamics, parameters, structural
from .v2_voice import contrasts
from .v4_shallow import solve, settings as previous, voice as previous_voice
from .v2_summary import read, check, values

DATASETS = ('rf1', 'sarcos', 'isolet', 'parkinsons')
DEV = tuple(range(8401, 8407))
SEEDS = tuple(range(8101, 8111))
ARMS = ('full', 'v4', 'feature', 'task', 'vector', 'element', 'h1', 'h3')
RIDGE = dict(rf1=.001, sarcos=.0001, isolet=.08)


@dataclass(frozen=True)
class Config:
    mapping: str
    level: float
    gamma1: float
    gamma2: float


def candidates(name):
    """A fixed set of maps and strengths. Include the paired V4 preset."""
    if name not in DATASETS:
        raise ValueError('Unknown regression study')
    _, a, b = previous(name)
    yield Config('v4', 0., a, b)
    if name == 'parkinsons':
        for slope in (0., 1.6):
            for a, b in ((8e-5, .002), (7e-5, .003), (6e-5, .004), (5e-5, .005)):
                yield Config('voice', slope, a, b)
    elif name == 'isolet':
        for level in (4., 6., 8.):
            for a, b in ((.075, .0016), (.3, .0008)):
                yield Config('ridge', level, a, b)
    else:
        for level in (2., 2.6):
            for f in (.25, .5, 1., 2.):
                yield Config('ridge', level, a, b*f)


def evidence(x, y, ridge):
    """RMS size of ridge coefficients relative to estimated noise.

    A positive scaling function downstream keeps every coordinate available.
    These are heuristic scores. The residual variance is in-sample and the
    design can be highly correlated. No hypothesis test is performed.
    """
    n, p = x.shape
    gram = x.T@x/n
    inv = linear_solve(gram+ridge*np.eye(p), np.eye(p), assume_a='pos')
    w = inv @ (x.T@y/n)
    # diag(inv @ gram @ inv) for a symmetric inverse
    variance = np.diag(inv)-ridge*np.sum(inv**2, axis=0)
    noise = np.maximum((y-x@w).var(axis=0), 1.e-10)
    se = np.sqrt(np.maximum(variance/n, 1.e-10)[:, None]*noise)
    return np.sqrt(np.mean((w/se)**2, axis=1))


def geometry(name, raw):
    """Return the unweighted basis and training-only relevance signal."""
    if name == 'sarcos':
        # Center the seven angles before computing angle products. This
        # changes coordinates while leaving the polynomial span unchanged.
        center = raw[0][0][0][:, :7].mean(0)
        mapped = []
        for xs, ys in raw:
            x = xs[0].copy()
            x[:, :7] -= center
            mapped.append(([dynamics(x)]*len(ys), ys))
        parts = standardize(mapped)
    else:
        parts = design(name, raw)
    xs, ys = parts[0]
    if name == 'isolet':
        # All tasks regress the same letter index in a common kernel basis.
        x, y = np.vstack(xs), np.concatenate(ys)[:, None]
    else:
        x, y = xs[0], np.column_stack(ys)
    return parts, evidence(x, y, RIDGE[name])


def calibrated(parts, signal, level):
    """A monotone diagonal change of coordinates, strictly positive everywhere."""
    if not np.isfinite(level) or level <= 0 or not np.all(np.isfinite(signal)):
        raise ValueError('Expected a positive finite scale and finite evidence')
    gain = .025 + .975*np.clip(signal/level, 0., 1.)**4
    return [([x*gain for x in xs], ys) for xs, ys in parts]


def press(x, y, ridge=.008):
    """Mean squared leave-one-out residual for ridge with a free intercept.

    The feature map is held fixed for this internal training diagnostic.
    """
    n = len(y)
    if n < 2 or x.ndim != 2 or len(x) != n or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Need at least two rows and a positive finite ridge')
    inv = linear_solve(x@x.T + n*ridge*np.eye(n), np.eye(n), assume_a='pos')
    a = inv.sum(1)
    inv -= np.outer(a, a)/a.sum()
    return float(np.mean((inv@y/inv.diagonal())**2))


def voice(raw, rank=128):
    """Fit a shared Nyström basis and estimate patient-specific reliability."""
    parts = standardize([([contrasts(x) for x in xs], ys) for xs, ys in raw])
    gain = np.array([1.6, 1., 1., .6, 1.8, .7, .6, .4, .5])

    def shape(x):
        return x.clip(-4., 4.)*gain

    norm = [max(np.sqrt(np.mean(np.sum(shape(x)**2, axis=1))), 1.e-9)
            for x in parts[0][0]]
    sets = [([shape(x)/n for x, n in zip(xs, norm)], ys) for xs, ys in parts]
    anchors = np.vstack([x[:12] for x in sets[0][0]])

    def kernel(x):
        return .4*(x @ anchors.T) + .6*np.exp(-cdist(x, anchors, 'sqeuclidean'))

    vals, vectors = np.linalg.eigh(kernel(anchors))
    keep = np.flatnonzero(vals > 1.e-9)[-rank:]
    if not len(keep):
        raise ValueError('Degenerate voice landmarks')
    basis = vectors[:, keep] / np.sqrt(vals[keep])
    mapped = [([kernel(x) @ basis for x in xs], ys) for xs, ys in sets]
    return mapped, np.array([press(x, y) for x, y in zip(*mapped[0])])


def reliability(parts, errors, slope):
    factors = np.exp(np.clip(slope*(.85-errors), np.log(.7), np.log(1.65)))
    return [([x*r for x, r in zip(xs, factors)], ys) for xs, ys in parts]


def variants(name, pool, seed, configs, development=False):
    """Build a shared representation once per split, accounting for setup cost."""
    raw = split(pool, name, seed)
    if development:
        raw = raw[:2]
    maps, problems = {}, {}
    for arm, config in configs:
        kind, level = config.mapping, config.level
        key = (kind, level)
        if key not in problems:
            t0 = perf_counter()
            if kind == 'v4':
                parts = previous_voice(raw) if name == 'parkinsons' else design(name, raw)
                prep = perf_counter()-t0
            else:
                if kind not in maps:
                    base = voice(raw) if kind == 'voice' else geometry(name, raw)
                    maps[kind] = (base, perf_counter()-t0)
                base, setup = maps[kind]
                t0 = perf_counter()
                parts = reliability(*base, level) if kind == 'voice' else calibrated(*base, level)
                prep = setup+perf_counter()-t0
            problems[key] = (parts, prep)
        parts, prep = problems[key]
        mode = 'full' if arm in ('v4', 'candidate') else arm
        opts = parameters(name, mode)
        cap = 200000 if (name, arm) == ('rf1', 'task') else 30000
        opts.update(gamma1=config.gamma1, gamma2=config.gamma2, max_iter=cap)
        start = perf_counter()
        p = Problem(*parts[0])
        model, log = solve(name, p, opts)
        seconds = perf_counter()-start
        row = dict(dataset=name, seed=seed, variant=arm, **vars(config), mode=opts['mode'],
                   phi=opts['phi'], h=opts['h'], solver='hybrid' if log else 'admm',
                   **structural(model, p.p), steps=model.n_iter_, residual=model.residual_,
                   converged=int(model.converged_), smooth_pairs=log.smooth_pairs if log else '',
                   setup_seconds=prep, fit_seconds=seconds)
        row.update({'val_'+k: v for k, v in score(model, parts[1]).items()})
        if not development:
            row.update(score(model, parts[2]))
        yield row


def config_of(row):
    return Config(row['mapping'], *[float(row[f]) for f in ('level', 'gamma1', 'gamma2')])


def select(name, rows):
    """Among near-optimal development presets choose most exact zero rows."""
    grid = list(candidates(name))
    if len(rows) != len(DEV)*len(grid):
        raise ValueError('Incomplete candidate sweep')
    scores = {}
    for config in grid:
        subset = check([r for r in rows if config_of(r) == config], DEV)
        if any(r['dataset'] != name or r['variant'] != 'candidate' or
               not int(r['converged']) or {'nmse','ev','mae'} & r.keys() for r in subset):
            raise ValueError('Invalid development data')
        scores[config] = (values(subset,'val_nmse').mean(), values(subset,'row_zero').mean())
    slack = .0025 if name == 'parkinsons' else .03
    limit = min(v[0] for v in scores.values())*(1+slack)
    return min((c for c in grid if scores[c][0] <= limit),
               key=lambda c: (-scores[c][1], scores[c][0]))


def paths(folder, name):
    stem = 'v5_shallow_'+name
    return folder/(stem+'_dev.csv'), folder/(stem+'.csv')


def run(name, folder, data, development):
    dev, confirmation = paths(folder, name)
    pool = load_pool(data, name)
    seeds = DEV if development else SEEDS
    if development:
        configs = [('candidate', c) for c in candidates(name)]
    else:
        config = select(name, read(dev))
        configs = [(arm, next(candidates(name)) if arm == 'v4' else config) for arm in ARMS]
    with (dev if development else confirmation).open('w', newline='') as f:
        writer = None
        for seed in seeds:
            for row in variants(name, pool, seed, configs, development):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            print(name, seed, flush=True)
    if development:
        print('Selected', name, select(name, read(dev)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/v5'))
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for name in args.dataset:
            run(name, args.out, args.data_dir, args.dev)
