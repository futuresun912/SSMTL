"""Two rounds of label acquisition for COVER, with fixed V7 training and natural holdouts."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax
import torch

from ssmtl.deep import scores
from .v2_summary import check, read, save
from .v4_cover import _validate
from .v4_structure_summary import DIRECTIONS
from .v5_cover import draw, report
from .v6_sampling import POOL, pool_indices
from .v7_cover import SEEDS, config, fit
from .v7_map import TerrainEvidence

DEV = tuple(range(11201, 11211))
FIRST, BUDGET = 700, 1200


def _terrain(x):
    elevation, vertical = x[:, 0], x[:, 4]
    return np.column_stack((8*elevation, 4*(elevation-vertical), 1.5*x[:, 3],
                            2*vertical, x[:, 5], x[:, 9], 2*x[:, 6:9], 4*x[:, 2],
                            3700*x[:, 10:14], 440*x[:, 14:]))


def first_batch(x, seed):
    """Weighted sampling within the feature-only frame. Equal features get equal mass."""
    _, group, counts = np.unique(np.column_stack((x[:, 10:14].argmax(1), x[:, 0]//150)),
                                 axis=0, return_inverse=True, return_counts=True)
    mass = counts[group.ravel()].astype(float)**(-.4)
    return np.random.default_rng(seed).choice(len(x), FIRST, replace=False, p=mass/mass.sum())


def second_batch(x, first, labels, seed):
    """Select the remaining labels using only the first round as a reference."""
    remaining = np.setdiff1d(np.arange(len(x)), first)
    z = _terrain(x)
    distance, near = cKDTree(z[first]).query(z[remaining], k=24)
    w = (1 + distance/600.)**(-4)
    p = (w[:, :, None]*np.eye(7)[labels[near]]).sum(1)/w.sum(1, keepdims=True)
    freq = np.bincount(labels, minlength=7).clip(min=3).astype(float)
    uncertainty = (p*(1-p)) @ (freq**(-.95))
    # Avoid dependence on roundoff when the initial labels are all identical.
    uncertainty = np.maximum(uncertainty, 0.)
    mass = (uncertainty + .04*uncertainty.mean()) * np.sqrt((distance[:, 0]/600.).clip(.3, 2.))
    if np.unique(labels).size == 1 or not mass.any():
        mass.fill(1.)
    return np.random.default_rng(seed+1).choice(remaining, BUDGET-FIRST, replace=False,
                                               p=mass/mass.sum())


def acquire(features, reveal, seed):
    """Ask for labels at local pool offsets twice. Return offsets and observed labels in order."""
    x = np.asarray(features, dtype=float)
    _validate(x)
    if len(x) < BUDGET:
        raise ValueError('The candidate frame cannot cover the label budget')

    def query(ids):
        y = np.asarray(reveal(ids.copy()))
        if (y.shape != ids.shape or not np.issubdtype(y.dtype, np.integer)
                or np.any(y < 0) or np.any(y >= 7)):
            raise ValueError('Expected one integer label from 0 through 6 per requested row')
        return y.astype(np.int64)

    first = first_batch(x, seed)
    initial = query(first)
    second = second_batch(x, first, initial, seed)
    return np.concatenate((first, second)), np.concatenate((initial, query(second)))


def record(x, y, seed, *, dev=False):
    # The benchmark uses labels for its stratified holdouts. Discard its training split.
    _, va, te = draw(y, seed, 'natural')
    t, u = perf_counter(), process_time()
    frame = pool_indices(len(x), va, te, seed)
    offsets, labels = acquire(x[frame], lambda ids: y[frame[ids]], seed)
    tr = frame[offsets]
    elapsed, cpu = perf_counter()-t, process_time()-u

    ix = va if dev else te
    counts = np.bincount(labels, minlength=7)
    prior = torch.zeros(7)
    row = dict(seed=seed, design='active', arm='full', split='validation' if dev else 'test',
               config=config(seed, 'full'), pool_size=len(frame),
               initial_counts=np.bincount(labels[:FIRST], minlength=7).tolist(),
               counts=counts.tolist(), val_counts=np.bincount(y[va]).tolist(),
               eval_counts=np.bincount(y[ix]).tolist(), prior=prior.tolist(),
               acquisition_seconds=elapsed, acquisition_cpu=cpu)
    if counts.min() < 2:
        return dict(row, status='insufficient_class_support')

    t, u = perf_counter(), process_time()
    mapping, train, teacher = TerrainEvidence.fit_transform(x[tr], labels)
    feature_time, feature_cpu = perf_counter()-t, process_time()-u
    t, u = perf_counter(), process_time()
    net, weight, initial = fit(train, labels, teacher, seed, 'full')
    fit_time, fit_cpu = perf_counter()-t, process_time()-u
    query, base = mapping.transform(x[ix])
    control = scores(y[ix], np.log(2*softmax(np.log(base), axis=1)))
    return dict(row, status='ok', initial=initial, feature_seconds=feature_time,
                feature_cpu=feature_cpu, fit_seconds=fit_time, fit_cpu=fit_cpu,
                teacher=control, **report(net, query, y[ix], weight, prior))


def compare(active, natural):
    """Match every test seed, rejecting incomplete panels instead of removing failed fits."""
    arms = dict(active=check(active, SEEDS),
                natural=check([r for r in natural if r['arm'] == 'full'], SEEDS))
    for design, rows in arms.items():
        for r, ref in zip(rows, arms['natural']):
            if (r['arm'] != 'full' or r['design'] != design or r['split'] != 'test'
                    or r['config'] != config(r['seed'], 'full') or r['prior'] != [0.]*7
                    or r['val_counts'] != ref['val_counts'] or r['eval_counts'] != ref['eval_counts']
                    or sum(r['val_counts']) != 400 or sum(r['eval_counts']) != 400
                    or len(r['counts']) != 7 or sum(r['counts']) != BUDGET or min(r['counts']) < 2):
                raise ValueError('Incomplete fit or unmatched test conditions')
            if design == 'active' and (r['status'] != 'ok' or r['pool_size'] != POOL
                    or len(r['initial_counts']) != 7 or sum(r['initial_counts']) != FIRST
                    or any(a < 0 or a > b for a, b in zip(r['initial_counts'], r['counts']))):
                raise ValueError('Invalid label budget or acquisition failure')
            if (len(r['task_auc']) != 7 or not np.isclose(np.mean(r['task_auc']), r['auc'])
                    or len(r['layers']) != 3):
                raise ValueError('Expected seven task AUCs and three hidden layers')

    def metrics(r):
        task = {f'auc_{i}': v for i, v in enumerate(r['task_auc'], 1)}
        strict = all(np.all(sign*np.diff([a[key] for a in r['layers']]) > 0)
                     for key, sign in DIRECTIONS.items())
        return dict(acc=r['acc'], auc=r['auc'], top1=r['top1'], teacher_auc=r['teacher']['auc'],
                    **task, all_strict=int(strict))

    a, n = ([metrics(r) for r in rows] for rows in arms.values())
    result = []
    for key in a[0]:
        x, y = (np.asarray([r[key] for r in rows], float) for rows in (a, n))
        if not np.all((0 <= x) & (x <= 1) & (0 <= y) & (y <= 1)):
            raise ValueError('Invalid probability or ratio')
        d = x-y
        result.append(dict(metric=key, runs=len(d), natural=y.mean(), natural_sd=y.std(ddof=1),
                           active=x.mean(), active_sd=x.std(ddof=1), active_minus_natural=d.mean(),
                           paired_sd=d.std(ddof=1), wins=int((d>0).sum()), ties=int((d==0).sum())))
    return result


def run(data_dir, out, dev=False):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data_dir/'cover.npz') as data:
        x, y = data['X'], data['y']
    path = out/('v7_active_dev.jsonl' if dev else 'v7_active.jsonl')
    with path.open('w') as stream:
        for seed in DEV if dev else SEEDS:
            row = record(x, y, seed, dev=dev)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print('active', seed, row['status'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v7'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dev', action='store_true')
    mode.add_argument('--summary', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.summary:
        pairs = compare(read(args.out/'v7_active.jsonl'), read(args.out/'v7_cover_natural.jsonl'))
        save(args.out/'v7_active_summary.csv', pairs)
    else:
        run(args.data_dir, args.out, args.dev)
