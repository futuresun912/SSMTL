"""Paired raw-input CPU benchmarks for natural COVER with the fastest V7 predictor."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .v2_summary import read, save, values
from .v5_cover import draw, normalized
from .v7_benchmark import REPEATS, SIZES, TOL, verify
from .v7_cached import CachedPredictor
from .v8_cover import Predictor, Terrain, fit, SEEDS as SPLITS


SEEDS = SPLITS[:3]


def dense_reference(train, labels, seed, query):
    """Independently refit V8, skipping the packed inference representation."""
    mapping, views, teacher = Terrain.fit_transform(train, labels)
    net, weight, _ = fit(views, labels, teacher, seed)
    with torch.inference_mode():
        z = net(torch.as_tensor(mapping.transform(query)[0]))
        return (normalized(z, weight, torch.zeros(7))-np.log(2.)).exp().numpy()


def pair(jobs, seed, stage, n, repeat):
    order = ('v7', 'v8') if (seed + repeat) % 2 else ('v8', 'v7')
    row = dict(seed=seed, stage=stage, n=n, repeat=repeat, first=order[0])
    outputs = {}
    for version in order:
        run = jobs[version]
        begin, cpu = perf_counter(), process_time()
        outputs[version] = run()
        row[version+'_cpu'] = process_time()-cpu
        row[version+'_wall'] = perf_counter()-begin
    return row, outputs


def benchmark(x, y, predictor=Predictor):
    for seed in SEEDS:
        tr, _, te = draw(y, seed, 'natural')
        train, labels, query = x[tr], y[tr], x[te]
        if (train.shape != (1200, 54) or query.shape != (400, 54)
                or np.unique(np.r_[tr, te]).size != 1600):
            raise ValueError('Expected disjoint natural COVER training and query tables')
        jobs = dict(v7=partial(CachedPredictor.train, train, labels, seed),
                    v8=partial(predictor.train, train, labels, seed))
        if seed == SEEDS[0]:
            for run in jobs.values():
                run()
        row, models = pair(jobs, seed, 'train', len(tr), 0)
        reference = dense_reference(train, labels, seed, query)
        try:
            errors = verify(models['v8'], query, reference)
        except ValueError as e:
            raise ValueError('V8 probability or batch consistency check failed') from e
        yield dict(**row, **errors)
        for n in SIZES:
            batch = query[:n]
            jobs = {tag: partial(model.predict_proba, batch) for tag, model in models.items()}
            for run in jobs.values():
                run()
            for i in range(REPEATS):
                row, _ = pair(jobs, seed, 'predict', n, i)
                yield dict(**row, **errors)
        print('Completed timing split', seed, flush=True)


def ratios(rows):
    expected = {(s, 'train', 1200, 0) for s in SEEDS}
    expected.update((s, 'predict', n, i) for s in SEEDS for n in SIZES for i in range(REPEATS))
    keys = {(int(r['seed']), r['stage'], int(r['n']), int(r['repeat'])) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError('Missing, duplicate or unexpected timing pairs')
    errors = {}
    for r in rows:
        seed = int(r['seed'])
        first = 'v7' if (seed+int(r['repeat'])) % 2 else 'v8'
        test = float(r['reference_error']), float(r['batch_error'])
        if (r['first'] != first or any(not 0. <= t <= TOL for t in test)
                or errors.setdefault(seed, test) != test):
            raise ValueError('Unexpected order or failed probability checks')
    report = []
    for n in (1200, *SIZES):
        block = [r for r in rows if int(r['n']) == n]
        item = dict(stage=block[0]['stage'], n=n, pairs=len(block))
        for clock in ('cpu', 'wall'):
            old, new = [values(block, tag+'_'+clock) for tag in ('v7', 'v8')]
            if min(old.min(), new.min()) <= 0:
                raise ValueError('Expected positive times')
            item['v7_'+clock+'_ms'] = float(np.median(old)*1000.)
            item['v8_'+clock+'_ms'] = float(np.median(new)*1000.)
            item[clock] = float(np.median(old/new))
        report.append(item)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v8'))
    p.add_argument('--summary', action='store_true')
    args = p.parse_args()
    archive = args.out/'v8_speed.csv'
    torch.set_num_threads(1)
    if not args.summary:
        args.out.mkdir(exist_ok=True, parents=True)
        with threadpool_limits(limits=1), np.load(args.data_dir/'cover.npz') as source:
            rows = list(benchmark(source['X'], source['y']))
            ratios(rows)
            save(archive, rows)
    for row in ratios(read(archive)):
        print(row)
