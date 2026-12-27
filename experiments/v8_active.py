"""Single-batch COVER acquisition from 24,000 feature vectors and 1,200 labels."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import cKDTree
import torch

from ssmtl.deep import scores
from .v2_summary import check, read, save
from .v5_audit import validate_scores
from .v5_cover import draw, report
from .v6_audit import summarize_scores
from .v6_sampling import POOL, pool_indices
from .v7_cover import config, fit
from .v7_map import _check, TerrainEvidence

SEEDS = tuple(range(13101, 13121))
DEV = tuple(range(12101, 12111))
BUDGET = 1200
ROUNDS = 5
SHORTLIST = 12
SOIL = 200.


def _centers(z, soil, centers):
    """One approximate Lloyd iteration, projecting each centroid onto a member."""
    distance, near = cKDTree(z[centers]).query(z, k=SHORTLIST)
    mismatch = soil[centers[near]] != soil[:, None]
    cost = distance**2 + 2*SOIL**2*mismatch
    groups = near[np.arange(len(z)), cost.argmin(1)]
    # Keep even duplicate or tied points in their own cells.
    groups[centers] = np.arange(len(centers))
    count = np.bincount(groups)
    mean = np.array([np.bincount(groups, weights=c)/count for c in z.T]).T
    prop = np.bincount(40*groups+soil, minlength=40*len(centers)).reshape(-1, 40)/count[:, None]
    # Squared distance to the mean of the scaled one-hot soil vector up to a cell constant.
    score = ((z-mean[groups])**2).sum(1) - 2*SOIL**2*prop[groups, soil]
    order = np.lexsort((score, groups))
    return order[np.r_[0, count[:-1].cumsum()]]


def representatives(features, seed, *, budget=BUDGET):
    """Return offsets using only the unlabeled frame. No query rows enter this map."""
    x = np.asarray(features, dtype=float)
    _check(x)
    if not isinstance(budget, (int, np.integer)) or budget not in (BUDGET, 1600):
        raise ValueError('Use a 1,200- or 1,600-label design')
    if len(x) < budget:
        raise ValueError('Insufficient candidate rows')
    e = x[:, 0]
    area = x[:, 10:14].argmax(1)
    soil = x[:, 14:].argmax(1)
    mid = np.isin(area, [0, 2]) * (.6*np.exp(-((e-2750)/190)**2))
    low = 1.3*np.exp(-((e-2250)/350)**2)
    high = .8*np.exp(-((e-3450)/150)**2)
    cell = area*2000 + soil*50 + (e//120).astype(int)
    mass = np.bincount(cell)[cell].astype(float)**(-.05)*(1+mid+low+high)
    centers = np.random.default_rng(seed).choice(len(x), budget, replace=False, p=mass/mass.sum())
    z = np.column_stack((9*e, 4*(e-x[:, 4]), x[:, 3], 2*x[:, 4], x[:, 5],
                         x[:, 9], x[:, 6:9], 3*x[:, 2], 8500*area))
    for _ in range(ROUNDS):
        centers = _centers(z, soil, centers)
    return centers


def acquire(features, reveal, seed):
    """Call the label oracle once after finalizing all 1,200 unique offsets."""
    offsets = representatives(features, seed)
    labels = np.asarray(reveal(offsets.copy()))
    if (labels.shape != offsets.shape or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0) or np.any(labels >= 7)):
        raise ValueError('Expected one integer class from 0 through 6 per selected row')
    return offsets, labels.astype(np.int64)


def _selection(x, y, seed):
    # The benchmark uses class labels for stratification only. Ignore its training split.
    _, va, te = draw(y, seed, 'natural')
    frame = pool_indices(len(y), va, te, seed)
    offsets, labels = acquire(x[frame], lambda ids: y[frame[ids]], seed)
    return frame[offsets], va, te, labels


def select(x, y, seed):
    """Indices of the 1,200 acquired rows and the two natural 400-row holdouts."""
    return _selection(x, y, seed)[:3]


def record(x, y, seed, *, dev=False):
    t, u = perf_counter(), process_time()
    tr, va, te, labels = _selection(x, y, seed)
    wall, cpu = perf_counter()-t, process_time()-u
    ix = va if dev else te
    counts = np.bincount(labels, minlength=7)
    prior = torch.zeros(7)
    row = dict(seed=seed, design='active', arm='full', split='validation' if dev else 'test',
               config=config(seed, 'full'), pool_size=POOL, requests=[BUDGET], rounds=ROUNDS,
               counts=counts.tolist(), val_counts=np.bincount(y[va]).tolist(),
               eval_counts=np.bincount(y[ix]).tolist(), prior=prior.tolist(),
               acquisition_seconds=wall, acquisition_cpu=cpu)
    if counts.min() < 2:
        return dict(row, status='insufficient_class_support')
    u = process_time()
    mapping, train, teacher = TerrainEvidence.fit_transform(x[tr], labels)
    feature_cpu = process_time()-u
    u = process_time()
    net, weight, initial = fit(train, labels, teacher, seed, 'full')
    fit_cpu = process_time()-u
    query, base = mapping.transform(x[ix])
    return dict(row, status='ok', initial=initial, feature_cpu=feature_cpu, fit_cpu=fit_cpu,
                teacher=scores(y[ix], np.log(2*base)), **report(net, query, y[ix], weight, prior))


def run(data_dir, out, *, dev=False):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data_dir/'cover.npz') as data:
        x, y = data['X'], data['y']
    path = out/('v8_active_dev.jsonl' if dev else 'v8_active.jsonl')
    with path.open('w') as stream:
        for seed in DEV if dev else SEEDS:
            row = record(x, y, seed, dev=dev)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print('acquisition', seed, row['status'], row['counts'], flush=True)


def summarize(rows, *, dev=False):
    rows = check(rows, DEV if dev else SEEDS)
    for row in rows:
        counts = row['counts']
        if (row['arm'] != 'full' or row['design'] != 'active'
                or row['split'] != ('validation' if dev else 'test')
                or row['config'] != config(row['seed'], 'full')
                or row['prior'] != [0.]*7 or row['requests'] != [BUDGET]
                or row['pool_size'] != POOL or row['rounds'] != ROUNDS
                or len(counts) != 7 or sum(counts) != BUDGET
                or any(type(n) is not int or n < 0 for n in counts)
                or (dev and row['eval_counts'] != row['val_counts'])):
            raise ValueError('Unexpected split, budget or configuration')
        if row['status'] != 'ok' or min(counts) < 2:
            raise ValueError('Incomplete panel, inspect all acquisition outcomes in the JSONL')
        for key in ('eval_counts', 'val_counts'):
            if row[key] not in ([146,195,24,2,7,12,14], [146,195,25,2,6,12,14]):
                raise ValueError('Expected natural-prevalence holdout counts')
        for k in ('acquisition_cpu', 'feature_cpu', 'fit_cpu'):
            if not 0 < row[k] < np.inf:
                raise ValueError('Invalid CPU measurement')
        validate_scores(row, 7)
        for source in ('teacher', 'raw'):
            validate_scores(dict(row[source], layers=row['layers']), 7)
    cohorts = (dict(development=rows) if dev else
               dict(first=rows[:10], second=rows[10:], combined=rows))
    results = []
    for name, group in cohorts.items():
        entry = summarize_scores(group, 'active', 'full', 'fixed16', name)
        counts = np.array([r['counts'] for r in group])
        entry.update({f'count_{i}': n for i, n in enumerate(counts.mean(0), 1)})
        entry.update(min_count=int(counts.min()), teacher_auc=np.mean([r['teacher']['auc'] for r in group]))
        for key in ('acquisition_cpu', 'feature_cpu', 'fit_cpu'):
            entry[key] = np.median([r[key] for r in group])
        results.append(entry)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/v8'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dev', action='store_true')
    mode.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summary:
        development = summarize(read(args.out/'v8_active_dev.jsonl'), dev=True)
        test = summarize(read(args.out/'v8_active.jsonl'))
        save(args.out/'v8_active_summary.csv', development+test)
    else:
        run(args.data_dir, args.out, dev=args.dev)
