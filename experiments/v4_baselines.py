"""Paired three-strength validation paths on identical training representations."""
import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from ssmtl import Problem, Model
from .v4_shallow import (SEEDS, settings, voice, parameters, design, score, split,
                         load_pool, solve)


def control(problem, name, strength, rho, *, tol=2e-5, limit=12000):
    """ADMM for Lasso, GL or the Table A1 two-part row + column penalty.

    The prox of f(sum(X_l)) applies the same correction to every component.
    A common auxiliary copy for each block makes the regularizer separable.
    """
    if name not in ('lasso', 'gl', 'rmtfl') or not (rho > 0 and strength >= 0):
        raise ValueError('Expected a control family, nonnegative strength and positive rho')
    if not np.isfinite([strength, rho, tol]).all() or tol < 0 or not isinstance(limit, int) or limit < 1:
        raise ValueError('Expected finite parameters, nonnegative tolerance and positive iteration cap')
    h = 2 if name == 'rmtfl' else 1
    problem._prepare(rho/h)
    z = np.zeros((h, problem.p, problem.m))
    u = np.zeros_like(z)
    kappa = strength/rho

    def shrink(a, threshold, axis):
        radius = np.linalg.norm(a, axis=axis, keepdims=True)
        return a * np.maximum(0., 1-threshold/np.maximum(radius, 1.e-100))

    for step in range(1, limit+1):
        old = z
        v = z-u
        b = v.sum(0)
        w = v + (problem._prox(b)-b)/h
        u += 1.65*w - .65*z
        if name == 'lasso':
            z = np.sign(u)*np.maximum(np.abs(u)-kappa, 0.)
        elif name == 'gl':
            z = shrink(u, kappa, 2)
        else:
            col = kappa*np.sqrt(problem.p/problem.m)
            z = np.stack((shrink(u[0], kappa, 1), shrink(u[1], col, 0)))
        u -= z
        if step % 5 == 0 or step == limit:
            err = max(np.abs(w-z).max(), np.abs(z-old).max())/max(1., np.abs(z).max())
            if err <= tol:
                break
    bias = problem.ymean-(problem.xmean*z.sum(0)).sum(0)
    return Model(z, bias, step, float(err), bool(err <= tol))


def select(name, family, train, val):
    _, a, b = settings(name)
    problem = Problem(*train)
    opts = parameters(name, 'full')
    models = []
    for f in (.25, 1., 4.):
        if family == 'full':
            fit, _ = solve(name, problem, dict(opts, gamma1=a*f, gamma2=b*f))
        else:
            strength = f*b*(.5 if family == 'lasso' else 2.)
            fit = control(problem, family, strength, opts['rho'])
        models.append((score(fit, val)['nmse'], f, fit))
    best = min(models, key=lambda r: r[0])
    return best[2], dict(multiplier=best[1], val_nmse=best[0],
                         path=' '.join(str(t[0]) for t in models),
                         path_converged=sum(int(t[2].converged_) for t in models),
                         converged=int(best[2].converged_), steps=best[2].n_iter_)


def run(name, pool, seed):
    kind, _, _ = settings(name)
    raw = split(pool, name, seed)
    tr, va, te = voice(raw, kind=kind) if name == 'parkinsons' else design(name, raw)
    for family in ('full','lasso','gl','rmtfl'):
        model, meta = select(name, family, tr, va)
        yield dict(dataset=name, seed=seed, family=family, **meta, **score(model, te))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1), (args.out/'v4_baselines.csv').open('w', newline='') as f:
        writer = None
        for name in ('rf1', 'sarcos', 'isolet', 'parkinsons'):
            pool = load_pool(args.data_dir, name)
            for seed in SEEDS:
                for record in run(name, pool, seed):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=record, lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(record)
                    f.flush()
                print(name, seed, flush=True)
