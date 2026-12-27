"""Paired raw-row COVER timing, with an independently fitted dense V7 reference."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from .v2_summary import read, save, values
from .v5_cover import draw, normalized
from .v6_inference import CoverPredictor
from .v7_cover import Predictor, TerrainEvidence, fit


SEEDS = (11101, 11102, 11103)
SIZES = (1, 32, 400)
REPEATS = 5
TOL = 2.e-6


def dense_reference(x, y, seed, query):
    """Independently rebuild the training features and use the unpacked network."""
    mapping, train, teacher = TerrainEvidence.fit_transform(x, y)
    net, weight, _ = fit(train, y, teacher, seed)
    with torch.inference_mode():
        features, _ = mapping.transform(query)
        z = normalized(net(torch.as_tensor(features)), weight, torch.zeros(7))
        return (z - np.log(2.)).exp().numpy()


def verify(predictor, query, reference):
    """Compare the complete batch with prefixes and a nondividing chunk size."""
    full = predictor.predict_proba(query)
    split = predictor.predict_proba(query, chunk=37)
    prefix = [predictor.predict_proba(query[:n]) for n in SIZES[:-1]]
    for scores, n in zip((reference, full, split, *prefix),
                         (len(query), len(query), len(query), *SIZES[:-1])):
        if (scores.shape != (n, 7) or not np.isfinite(scores).all()
                or scores.min() < 0. or scores.max() > 1.
                or np.max(np.abs(scores.sum(1) - 1.)) > TOL):
            raise ValueError('Invalid COVER probabilities')
    errors = [np.max(np.abs(full[:len(p)] - p)) for p in (split, *prefix)]
    ref = float(np.max(np.abs(reference - full)))
    batch = float(max(errors))
    if max(ref, batch) > TOL:
        raise ValueError('V7 differs from the dense reference or across batches')
    return dict(reference_error=ref, batch_error=batch)


def paired(jobs, seed, stage, n, repeat):
    first = 'v6' if (seed + repeat) % 2 else 'v7'
    order = ('v6', 'v7') if first == 'v6' else ('v7', 'v6')
    row = dict(seed=seed, stage=stage, n=n, repeat=repeat, first=first)
    outputs = {}
    for key in order:
        operation = jobs[key]
        start, cpu = perf_counter(), process_time()
        outputs[key] = operation()
        row[key+'_cpu'] = process_time() - cpu
        row[key+'_wall'] = perf_counter() - start
    return row, outputs


def benchmark(x, y, *, cached=False):
    predictor = Predictor
    if cached:
        from .v7_cached import CachedPredictor
        predictor = CachedPredictor
    for seed in SEEDS:
        tr, va, te = draw(y, seed, 'natural')
        train, labels, val, valid, query = x[tr], y[tr], x[va], y[va], x[te]
        jobs = dict(v6=partial(CoverPredictor.train, train, labels, val, valid, seed,
                               smoothing=True),
                    v7=partial(predictor.train, train, labels, seed))
        if seed == SEEDS[0]:
            # Exclude one-time imports and optimizer initialization from both methods.
            for run in jobs.values():
                run()
        train_time, predictors = paired(jobs, seed, 'train', len(tr), 0)
        ref = dense_reference(train, labels, seed, query)
        errors = verify(predictors['v7'], query, ref)
        if cached:
            errors['predictor'] = 'cached'
        yield dict(**train_time, **errors)
        for n in SIZES:
            batch = query[:n]
            predict = {key: partial(model.predict_proba, batch)
                       for key, model in predictors.items()}
            for run in predict.values():
                run()
            for i in range(REPEATS):
                timing, _ = paired(predict, seed, 'predict', n, i)
                yield dict(**timing, **errors)
        print('Completed', seed, flush=True)


def ratios(rows):
    """Report medians of paired ratios, with equal weight per measured pair."""
    expected = {(s, 'train', 1200, 0) for s in SEEDS}
    expected.update((s, 'predict', n, i) for s in SEEDS for n in SIZES for i in range(REPEATS))
    keys = {(int(r['seed']), r['stage'], int(r['n']), int(r['repeat'])) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError('Incomplete or repeated timing pairs')
    for r in rows:
        first = 'v6' if (int(r['seed']) + int(r['repeat'])) % 2 else 'v7'
        if r['first'] != first or any(not 0. <= float(r[k]) <= TOL
                                      for k in ('reference_error', 'batch_error')):
            raise ValueError('Failed timing order or probability check')
    report = []
    for n in (1200, *SIZES):
        block = [r for r in rows if int(r['n']) == n]
        summary = dict(stage=block[0]['stage'], n=n, pairs=len(block))
        for clock in ('cpu','wall'):
            old, new = [values(block, tag+'_'+clock) for tag in ('v6', 'v7')]
            if min(old.min(), new.min()) <= 0:
                raise ValueError('Nonpositive elapsed time')
            summary[clock] = float(np.median(old/new))
        report.append(summary)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v7'))
    p.add_argument('--summary', action='store_true')
    p.add_argument('--cached', action='store_true',
                   help='Compare V6 with CachedPredictor in v7_fast.csv')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / ('v7_fast.csv' if args.cached else 'v7_benchmark.csv')
    torch.set_num_threads(1)
    if not args.summary:
        with threadpool_limits(limits=1), np.load(args.data_dir / 'cover.npz') as source:
            records = list(benchmark(source['X'], source['y'], cached=args.cached))
            ratios(records)
            save(archive, records)
    records = read(archive)
    if args.cached and any(r.get('predictor') != 'cached' for r in records):
        raise ValueError('Expected CachedPredictor measurements')
    for row in ratios(records):
        print(row)
