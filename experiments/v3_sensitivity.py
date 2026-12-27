"""Validation-only, one-factor sections through Figures 6 and A1."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ssmtl import Problem
from ssmtl.training import fit_ssmtlt
from .deep import split_indices
from sklearn.preprocessing import StandardScaler
from .shallow import load_pool, score, split, standardize

CENTERS = {'cover': (1e-6, 1e-6, 2), 'rf1': (1., 1., 10)}
SEEDS = (4101, 4102, 4103)


def grid(name):
    center = CENTERS[name]
    powers = range(-9, 1) if name == 'cover' else range(-3, 4)
    gamma = tuple(10.**i for i in powers)
    phi = range(2, 11) if name == 'cover' else (2, 5, 10, 20, 50, 100)
    yield center
    for i, choices in enumerate((gamma, gamma, phi)):
        for v in choices:
            if v != center[i]:
                yield (*center[:i], v, *center[i+1:])


def run_cover(data_dir, seed):
    with np.load(data_dir/'cover.npz') as f:
        x, y = f['X'], f['y']
    tr, va, _ = split_indices(y, 2000, seed)
    scaling = StandardScaler().fit(x[tr].astype(np.float32))
    train, val = (scaling.transform(x[i].astype(np.float32)).clip(-5, 5) for i in (tr, va))
    target = np.eye(7)[y[va].astype(int)]
    for g1, g2, phi in grid('cover'):
        model, log = fit_ssmtlt(train, y[tr], val, y[va], gamma1=g1, gamma2=g2, phi=phi,
                                seed=seed, analytic=True)
        with torch.inference_mode():
            probabilities = torch.sigmoid(model(torch.as_tensor(val))).numpy()
        error = np.mean((probabilities-target)**2, axis=0)
        yield dict(dataset='cover', seed=seed, gamma1=g1, gamma2=g2, phi=phi,
                   val_nmse=float(np.mean(error/target.var(0))), val_acc=log['val_acc'],
                   val_auc=log['val_auc'], iterations=log['epochs'], best_epoch=log['best_epoch'],
                   converged='')


def run_rf1(data_dir, seed):
    tr, va, _ = split(load_pool(data_dir, 'rf1'), 'rf1', seed)
    train, val = standardize([tr, va])
    problem = Problem(*train)
    n = len(train[0][0])
    for g1, g2, phi in grid('rf1'):
        fit = problem.fit(gamma1=g1/n, gamma2=g2/n, phi=phi, max_iter=50000, tol=1.e-5)
        yield dict(dataset='rf1', seed=seed, gamma1=g1, gamma2=g2, phi=phi,
                   val_nmse=score(fit, val)['nmse'], val_acc='', val_auc='',
                   iterations=fit.n_iter_, best_epoch='', converged=int(fit.converged_))


def save(name, args):
    with (args.out/f'v3_sensitivity_{name}.csv').open('w', newline='') as f:
        writer = None
        for seed in args.seeds:
            for r in (run_cover if name == 'cover' else run_rf1)(args.data_dir, seed):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=r, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(r)
                f.flush()
                print(name, seed, r['gamma1'], r['gamma2'], r['phi'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--dataset', nargs='+', choices=CENTERS, default=list(CENTERS))
    p.add_argument('--out', type=Path, default=Path('runs/v3'))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name in args.dataset:
            save(name, args)
