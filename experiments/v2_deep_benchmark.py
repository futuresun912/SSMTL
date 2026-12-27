"""Compare identical sparse logits with batched, full-width and reduced-width MLPs."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .v2_deep import fit_base, prepare, sparse_candidate
from .v2_deep_compact import compact


@torch.inference_mode()
def benchmark(model, inputs, blocks=9, reps=16):
    """Time a forward pass in milliseconds. Rotate the execution order."""
    versions = {'batched': model, 'subnets': compact(model, drop_empty=False),
                'compact': compact(model)}
    reference = model(inputs)
    for fn in versions.values():
        torch.testing.assert_close(fn(inputs), reference, atol=5.e-5, rtol=1.e-4)
        for _ in range(5):
            fn(inputs)
    order = list(versions)
    timings = {v: [] for v in versions}
    for _ in range(blocks):
        for v in order:
            start = perf_counter()
            for _ in range(reps):
                versions[v](inputs)
            timings[v].append((perf_counter()-start)*1000/reps)
        order = order[1:] + order[:1]
    return dict(rows=len(inputs), torch_version=torch.__version__, threads=torch.get_num_threads(),
                reps=reps, samples_ms=timings, median_ms={v: median(t) for v, t in timings.items()})


def run(data_dir, out, fit_fn=fit_base):
    """Refit the first seed in each cohort using its saved validation choice."""
    with (out / 'v2_deep_benchmark.jsonl').open('w') as f:
        for d in ('mnist', 'ssd'):
            with np.load(data_dir / f'{d}.npz') as data:
                x, y = data['X'], data['y']
            path = out / f'v2_deep_{d}.jsonl'
            records = {r['seed']: r for r in map(json.loads, path.read_text().splitlines())}
            for seed in (2023, 3101):
                row = records[seed]
                views, labels, augment = prepare(d, x, y, seed)
                model, _ = fit_fn(d, views, labels, seed, augment, 'cpu')
                train = torch.as_tensor(views[0])
                selected = sparse_candidate(model, train, row['strength'])
                if sum(w.count_nonzero().item() for w in selected.weights) != row['active_weights']:
                    raise ValueError('Refit differs from the saved run. Check platform and versions.')
                # Forward only. Use a training minibatch and a larger batch.
                for rows in (64, 512):
                    result = benchmark(selected, train[:rows])
                    print(json.dumps(dict(dataset=d, seed=seed, **result)), file=f, flush=True)
                    print(d, seed, rows, result['median_ms'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data_dir, args.out)
