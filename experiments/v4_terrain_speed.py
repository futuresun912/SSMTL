"""CPU time for repeated batches of 400 COVER queries on a fixed training set."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from .deep import split_indices
from .v4_cover import SEEDS, TerrainMap, transform


def timed(op):
    wall, cpu = perf_counter(), process_time()
    result = op()
    return result, (perf_counter()-wall)*1000, (process_time()-cpu)*1000


def benchmark(train, y, query, seed, repeats=3, chunk_size=256):
    mapper = TerrainMap()
    (_, setup, setup_cpu) = timed(lambda: mapper.fit_transform(train, y))
    uncached = lambda: transform((train, query), y)
    cached = lambda: mapper.transform(query, chunk_size)
    baseline, density = uncached()
    features, prob = cached()
    np.testing.assert_array_equal(features, baseline[1])
    np.testing.assert_allclose(prob, density[1], atol=1e-14, rtol=1e-14)
    methods = [('uncached', uncached), ('cached', cached)]
    timings = {key: [] for key, _ in methods}
    for _ in range(repeats):
        for key, op in methods:
            _, wall, cpu = timed(op)
            timings[key].append((wall, cpu))
        methods.reverse()
    row = dict(seed=seed, n_train=len(train), n_query=len(query), chunk_size=chunk_size,
               repeats=repeats, setup_ms=setup, setup_cpu_ms=setup_cpu,
               max_feature_error=float(np.abs(features-baseline[1]).max()),
               max_density_error=float(np.abs(prob-density[1]).max()))
    for i, clock in enumerate(('wall', 'cpu')):
        for key, pairs in timings.items():
            row[f'{key}_{clock}_ms'] = median(p[i] for p in pairs)
        row[f'{clock}_speedup'] = row[f'uncached_{clock}_ms']/row[f'cached_{clock}_ms']
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/v4'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.data_dir/'cover.npz') as source:
        x, y = source['X'], source['y']
    with threadpool_limits(limits=1), (args.out/'v4_terrain_speed.csv').open('w', newline='') as f:
        writer = None
        for seed in SEEDS[:3]:
            tr, _, te = split_indices(y, 2000, seed)
            row = benchmark(x[tr], y[tr], x[te], seed)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
