"""Acoustic regression with patient-specific input metrics, fitted on training only."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from ssmtl import Problem
from .shallow import split, standardize, load_pool, score
from .v2_shallow import parameters, structural
from .v2_voice import contrasts
from .v2_summary import check, read, save, values
from .v4_shallow import solve
from .v5_shallow import voice, reliability

DEV = tuple(range(9321, 9329))
SEEDS = tuple(range(9001, 9021))
GAIN = np.array([1.6, 1., 1., .6, 1.8, .7, .6, .4, .5])


@dataclass(frozen=True)
class Preset:
    name: str
    blend: float
    gamma1: float
    gamma2: float


BASE = Preset('v5', 0., 7e-5, .003)
GRID = (BASE, Preset('local', .55, 7e-5, .0035),
        Preset('local_sparse', .55, 6e-5, .0045),
        Preset('local_strong', .85, 7e-5, .0035),
        Preset('shared', 0., 7e-5, .0035))


def evidence(x, y, candidate_gains, ridge=.012):
    """Profile likelihood with unknown location and variance per patient.

    Each row of candidate_gains defines a diagonal metric. The covariance
    for that metric is the sum of linear and RBF kernels and white noise.
    Integrate a free intercept before profiling the common covariance scale.
    """
    if (x.ndim != 2 or len(x) < 2 or y.shape != (len(x),) or candidate_gains.ndim != 2
            or not all(np.isfinite(a).all() for a in (x, y, candidate_gains))
            or candidate_gains.shape[1] != x.shape[1] or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError('Need compatible observations, gains, and a positive ridge')
    n = len(x)
    grams = (x[None] * candidate_gains[:, None, :]**2) @ x.T
    sq = np.diagonal(grams, axis1=1, axis2=2)
    kernels = .4*grams + .6*np.exp(2*grams - sq[:, :, None] - sq[:, None, :])
    kernels += n*ridge*np.eye(n)
    rhs = np.column_stack([np.ones(n), y])
    scores = []
    for k in kernels:
        factor = cho_factor(k, check_finite=False)
        h = rhs.T @ cho_solve(factor, rhs, check_finite=False)
        residual = max(h[1, 1] - h[0, 1]**2/h[0, 0], 1.e-12)
        scores.append(-np.log(factor[0].diagonal()).sum() -
                      .5*(np.log(h[0, 0]) + (n-1)*np.log(residual)))
    return np.array(scores)


def geometry(raw):
    parts = standardize([([contrasts(x) for x in xs], ys) for xs, ys in raw])
    parts = [([x.clip(-4., 4.) for x in xs], ys) for xs, ys in parts]
    gains = GAIN*np.vstack((np.ones(len(GAIN)), 1+3*np.eye(len(GAIN))))
    gains /= np.linalg.norm(gains, axis=1, keepdims=True)
    weights, errors = [], []
    for x,y in zip(*parts[0]):
        weights.append(softmax(.5*evidence(x, y, gains)))
        a = x*gains[0]
        k = .4*(a @ a.T) + .6*np.exp(-cdist(a,a,'sqeuclidean'))
        n = len(a)
        inv = cho_solve(cho_factor(k + n*.012*np.eye(n)), np.eye(n))
        u = inv.sum(1)
        inv -= np.outer(u,u)/u.sum()
        errors.append(np.mean(((inv@y)/inv.diagonal())**2))
    return parts, np.array(weights), gains, np.array(errors)


def mapping(prepared, blend, rank=128):
    """Shrink the expected squared gains to the common metric before mapping."""
    if not 0 <= blend <= 1 or rank < 1:
        raise ValueError('Need a convex combination and positive rank')
    parts, weights, gains, errors = prepared
    scales = np.sqrt(blend*(weights @ (gains**2)) + (1-blend)*gains[0]**2)
    norms = np.array([np.sqrt(np.sum((x*k)**2)/len(x)) for x,k in zip(parts[0][0], scales)])
    scales /= np.maximum(norms,1.e-9)[:,None]
    sets = [([x*k for x,k in zip(xs,scales)],ys) for xs,ys in parts]
    anchors = np.vstack([x[:8] for x in sets[0][0]])

    def kernel(x):
        return .4*(x @ anchors.T) + .6*np.exp(-cdist(x,anchors,'sqeuclidean'))

    vals, vecs = np.linalg.eigh(kernel(anchors))
    keep = np.flatnonzero(vals > 1.e-9)[-rank:]
    if len(keep) == 0:
        raise ValueError('Degenerate landmark matrix')
    basis = vecs[:,keep]/np.sqrt(vals[keep])
    mapped = []
    for xs,ys in sets:
        blocks = np.split(kernel(np.vstack(xs))@basis, np.cumsum(list(map(len,xs)))[:-1])
        mapped.append((blocks,ys))
    return reliability(mapped, errors, 1.6)


def evaluate(raw, seed, config, arm, prepared=None):
    start, cpu = perf_counter(), process_time()
    if config == BASE:
        parts = reliability(*voice(raw), 1.6)
    else:
        parts = mapping(prepared if prepared is not None else geometry(raw), config.blend)
    setup = perf_counter()-start
    t0 = perf_counter()
    opts = parameters('parkinsons', 'full')
    opts.update(gamma1=config.gamma1, gamma2=config.gamma2)
    p = Problem(*parts[0])
    model, log = solve('parkinsons', p, opts)
    fit_seconds, cpu_seconds = perf_counter()-t0, process_time()-cpu
    row = dict(dataset='parkinsons', seed=seed, variant=arm, preset=config.name,
               blend=config.blend, gamma1=config.gamma1, gamma2=config.gamma2,
               h=opts['h'], phi=opts['phi'], mode=opts['mode'], solver='hybrid',
               n_train=sum(map(len,parts[0][1])), n_val=sum(map(len,parts[1][1])),
               **structural(model, p.p), steps=model.n_iter_, residual=model.residual_,
               converged=int(model.converged_), smooth_pairs=log.smooth_pairs)
    row.update({'val_'+k: v for k,v in score(model, parts[1]).items()})
    if len(parts) == 3:
        row.update(n_test=sum(map(len,parts[2][1])), setup_seconds=setup,
                   fit_seconds=fit_seconds, cpu_seconds=cpu_seconds, **score(model,parts[2]))
    return row


def develop(pool,out):
    rows = []
    for seed in DEV:
        raw = split(pool, 'parkinsons', seed)[:2]
        prepared = geometry(raw)
        for config in GRID:
            rows.append(evaluate(raw, seed, config, 'candidate', prepared))
        print('development',seed,flush=True)
    save(out/'v6_voice_dev.csv',rows)


def select(rows):
    """Prefer exact row zeros among V6 candidates within 0.25% of best nMSE."""
    if len(rows) != len(GRID)*len(DEV):
        raise ValueError('Incomplete development table')
    trials = {}
    for c in GRID:
        block = check([r for r in rows if r['preset']==c.name],DEV)
        for r in block:
            if (r['variant'] != 'candidate' or not int(r['converged'])
                    or (int(r['n_train']), int(r['n_val'])) != (3508,1176)
                    or {'nmse','ev','mae'} & r.keys()
                    or any(float(r[k]) != getattr(c,k) for k in ('blend','gamma1','gamma2'))):
                raise ValueError('Expected converged validation results without holdout scores')
        if c != BASE:
            trials[c] = values(block,'val_nmse').mean(), values(block,'row_zero').mean()
    limit = min(v[0] for v in trials.values())*1.0025
    return min((c for c in trials if trials[c][0] <= limit),
               key=lambda c: (-trials[c][1], trials[c][0]))


def confirmation(pool, preset):
    rows = []
    for seed in SEEDS:
        raw = split(pool, 'parkinsons', seed)
        arms = [('v5',BASE),('full',preset)]
        for arm,config in (arms if seed%2 else arms[::-1]):
            rows.append(evaluate(raw,seed,config,arm))
        print('paired',seed,flush=True)
    return rows


def summarize(rows, preset):
    if len(rows) != 2*len(SEEDS):
        raise ValueError('Incomplete paired measurements')
    matched = {}
    for name,config in [('v5',BASE),('full',preset)]:
        matched[name] = check([r for r in rows if r['variant']==name],SEEDS)
        for r in matched[name]:
            if (r['preset'] != config.name or r['dataset'] != 'parkinsons'
                    or r['mode'] != 'full' or int(r['h']) != 2 or float(r['phi']) != 2.
                    or not int(r['converged']) or int(r['features']) != 128
                    or float(r['residual']) > 1.e-6
                    or (int(r['n_train']), int(r['n_val']), int(r['n_test'])) != (3508,1176,1191)
                    or any(float(r[k]) != getattr(config,k) for k in ('blend','gamma1','gamma2'))
                    or not np.isclose(1.-int(r['active_rows'])/128,float(r['row_zero']))):
                raise ValueError('Unexpected model, split or solver settings')
    out = []
    for label, sl in [('primary',slice(10)),('repeat',slice(10,None)),('combined',slice(None))]:
        for arm,block in matched.items():
            summary = dict(cohort=label,variant=arm,runs=len(block[sl]),preset=block[0]['preset'])
            for k in ('nmse','mae','ev','active_rows','row_zero','entry_zero','setup_seconds',
                      'fit_seconds','cpu_seconds'):
                v = values(block[sl],k)
                summary[k],summary[k+'_sd'] = v.mean(),v.std(ddof=1)
            delta = values(matched['v5'][sl],'nmse') - values(block[sl],'nmse')
            base = values(matched['v5'][sl],'cpu_seconds')
            summary.update(nmse_gain=delta.mean(), paired_sd=delta.std(ddof=1),
                           wins=int((delta > 1.e-8).sum()),losses=int((delta < -1.e-8).sum()),
                           cpu_ratio=np.median(base/values(block[sl],'cpu_seconds')))
            out.append(summary)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v6'))
    parser.add_argument('--summary',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        if not args.summary:
            data = load_pool(args.data_dir,'parkinsons')
            develop(data,args.out)
        winner = select(read(args.out/'v6_voice_dev.csv'))
        print('Selected',winner,flush=True)
        if not args.summary:
            save(args.out/'v6_voice.csv', confirmation(data,winner))
        save(args.out/'v6_voice_summary.csv',summarize(read(args.out/'v6_voice.csv'),winner))
